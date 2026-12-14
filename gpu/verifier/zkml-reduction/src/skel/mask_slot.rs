//! The layer mask slot of oracle 1 (main) under the masked build (d0 D17): where it
//! sits, and how the round-mask blocks, scalar groups and FT blinding columns fill it.
//! Shape-only code: no secret value is read here.

use crate::fasr_next::field::B;
use crate::fasr_next::fs::{FsChain, Tag};
use super::msc_prove::{block_cells, cell_in_block, coeff_start, mask_counter, MASK_DEGREE_MAX};

/// Cells of the slot: `2^19`.
pub const LAYER_SLOT_LOG: u32 = 19;
pub const LAYER_SLOT_CELLS: u64 = 1 << LAYER_SLOT_LOG;

/// The slot `[2^log_n - 2^20, 2^log_n - 2^19)` of the main oracle `(log_n, log_m)` for a layer
/// whose data ends at `data_end` (highest used cell + 1). At `(31, 6)` the start is
/// 2,146,435,072 (index >> 19 = 4094). Refused by name: the data reaches the slot, the oracle
/// is too small for it, or the slot meets the pad sub-cube `[2^log_n - 2048 2^log_m, 2^log_n)` (d0 v7 D15).
pub fn layer_mask_slot(log_n: u32, log_m: u32, data_end: u64) -> Result<(u64, u64), String> {
    if log_n < 21 || log_n > 40 {
        return Err(format!("layer mask slot: main oracle 2^{log_n} cells has no room for the slot"));
    }
    let top = 1u64 << log_n;
    let (start, end) = (top - (1 << (LAYER_SLOT_LOG + 1)), top - LAYER_SLOT_CELLS);
    if 11 + log_m > LAYER_SLOT_LOG {
        return Err(format!("layer mask slot: pad sub-cube of 2^{} cells meets the slot", 11 + log_m));
    }
    if data_end > start {
        return Err(format!("layer data reaches the mask slot: data end {data_end} above slot start {start}"));
    }
    Ok((start, end))
}

/// The fixed regions of the layer slot (d0 v4 D17), as offsets inside the slot. No offset moves
/// when a count moves.
pub const R_B_START: u64 = 0;
pub const R_B_CELLS: u64 = 393_216;
pub const R_S_START: u64 = R_B_START + R_B_CELLS;
pub const R_S_CELLS: u64 = 65_536;
pub const R_F_START: u64 = R_S_START + R_S_CELLS;
pub const R_F_CELLS: u64 = 32_768;
pub const R_C_START: u64 = R_F_START + R_F_CELLS;
pub const R_C_CELLS: u64 = 32_768;
/// Cells of the frame of one round block (a 16-cell block fills its low 16 cells).
pub const ROUND_FRAME: u64 = 32;

/// First cell of the layer slot of the main oracle of `2^log_n` cells: `B = 2^log_n - 2^20`.
pub fn slot_base(log_n: u32) -> u64 {
    slot_base_checked(log_n).unwrap_or_else(|| panic!("main oracle of 2^{log_n} cells has no layer slot"))
}

/// [`slot_base`], or `None` unless `20 <= log_n < 64`.
pub fn slot_base_checked(log_n: u32) -> Option<u64> {
    1u64.checked_shl(log_n)?.checked_sub(1 << (LAYER_SLOT_LOG + 1))
}

/// Frame of round `j` of unit-round index `r_i` (rounds counted over the D7 list): `B + 32 (R_i + j)`.
pub fn round_frame_cell(log_n: u32, r_i: u64, j: u64) -> u64 {
    slot_base(log_n) + R_B_START + ROUND_FRAME * (r_i + j)
}

/// Cell 0 of scalar group `q` (R-S, d0 v4 D14): `B + 393,216 + 4 q`.
pub fn scal_group_cell(log_n: u32, q: u64) -> u64 {
    slot_base(log_n) + R_S_START + 4 * q
}

/// Cell 0 of the FT child scalar group `h` of unit `V_f` at round index `v` (R-F): `B + 458,752 +
/// 4 (4 V_f + 4 v + h)`.
pub fn ftsc_group_cell(log_n: u32, v_f: u64, v: u64, h: u64) -> u64 {
    slot_base(log_n) + R_F_START + 4 * (4 * v_f + 4 * v + h)
}

/// Where the parts of one layer's slot sit, as offsets inside the slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotPlan {
    /// Offset of the block of every round, in schedule order: `32 (R_i + j)` in region R-B.
    pub blocks: Vec<u64>,
    pub groups_start: u64,
    pub ftsc_start: u64,
    pub ft_start: u64,
}

/// The layer slot's regions (d0 v4 D17): round-mask frames of 32 cells in R-B (`round_degs` = the
/// mask degree `d'` of every round of every unit in the D7 list order), `n_groups` scalar groups
/// of 4 cells in R-S (D14), `n_ftsc` FT child scalar groups of 4 cells in R-F, and `ft_cells`
/// FT blinding cells in R-C. Refused by name when a region overflows or a degree is off the
/// table.
pub fn plan_slot(round_degs: &[usize], n_groups: u64, n_ftsc: u64, ft_cells: u64) -> Result<SlotPlan, String> {
    let mut blocks = Vec::with_capacity(round_degs.len());
    for (j, &d) in round_degs.iter().enumerate() {
        block_cells(d).map_err(|e| format!("layer mask slot: round {j}: {e}"))?;
        blocks.push(R_B_START + ROUND_FRAME * j as u64);
    }
    let over = |region: &str, got: u64, cap: u64| -> Result<(), String> {
        if got > cap {
            return Err(format!("layer mask slot overflow: region {region} holds {got} cells of {cap}"));
        }
        Ok(())
    };
    over("R-B", ROUND_FRAME * round_degs.len() as u64, R_B_CELLS)?;
    over("R-S", 4 * n_groups, R_S_CELLS)?;
    over("R-F", 4 * n_ftsc, R_F_CELLS)?;
    over("R-C", ft_cells, R_C_CELLS)?;
    debug_assert!(round_degs.iter().all(|&d| d <= MASK_DEGREE_MAX));
    Ok(SlotPlan { blocks, groups_start: R_S_START, ftsc_start: R_F_START, ft_start: R_C_START })
}

/// Frames of the FT blinding region R-C (d0 v4 D17): stack `f` with `ks[f] = k_f` takes a frame
/// of `8 x 2^k_f` cells, aligned to its size; frames go in decreasing size, then stack order,
/// from the region base. Returns the frame offset of every stack (inside R-C). Refused by name:
/// a size over the region.
pub fn ftbl_frames(ks: &[u32]) -> Result<Vec<u64>, String> {
    let mut order: Vec<usize> = (0..ks.len()).collect();
    order.sort_by_key(|&f| (std::cmp::Reverse(ks[f]), f));
    let mut off = vec![0u64; ks.len()];
    let mut at = 0u64;
    for f in order {
        if ks[f] > 20 {
            return Err(format!("layer mask slot: FT stack {f} of 2^{} entries has no frame", ks[f]));
        }
        let size = 8u64 << ks[f];
        if at % size != 0 {
            return Err(format!("layer mask slot: FT frame of stack {f} not aligned at {at}"));
        }
        off[f] = at;
        at += size;
    }
    if at > R_C_CELLS {
        return Err(format!("layer mask slot overflow: region R-C holds {at} cells of {R_C_CELLS}"));
    }
    Ok(off)
}

/// Cell of entry `u`, column `w` (0 = c, 1 = d), coordinate `t` of the frame of a stack with
/// `2^k` entries: `frame + u + 2^k (w + 2 t)` (d0 v4 D17, R-C); `t = 3` is the zero cell.
pub fn ftbl_cell(frame: u64, k: u32, u: u64, w: u64, t: u64) -> Result<u64, String> {
    if u >= 1 << k || w > 1 || t > 3 {
        return Err(format!("layer mask slot: FT cell (u {u}, w {w}, t {t}) outside a frame of 2^{k}"));
    }
    Ok(frame + u + (1u64 << k) * (w + 2 * t))
}

/// CPU reference of the FT blinding value (d0 D6 `fasr.zf.ftbl.v1`): label `(space, f, 3 (2 u + w)
/// + t)`, `u` the tree index, `w = 0` for c_u and 1 for d_u, as the device kernel computes it.
pub fn ftbl_value(seed: &[u8; 32], space: u32, f: u32, u: u64, w: u64, t: u64) -> u64 {
    let mut l = [0u8; 32];
    l[..16].copy_from_slice(b"fasr.zf.ftbl.v1\0");
    l[16..20].copy_from_slice(&space.to_le_bytes());
    l[20..24].copy_from_slice(&f.to_le_bytes());
    l[24..].copy_from_slice(&(3 * (2 * u + w) + t).to_le_bytes());
    let p = 18_446_744_069_414_584_321u128;
    blake3::keyed_hash(seed, &l).as_bytes().chunks_exact(8).rev().fold(0u128, |acc, c| {
        let limb = u64::from_le_bytes(c.try_into().expect("8 bytes")) as u128;
        ((acc << 64) | limb) % p
    }) as u64
}

/// Order guard of the FT blinds c, d of a layer (FB-O1, ZL8 r2 6 (c)): they sit in the layer main
/// commitment (R-C), so the main root must be absorbed before the first ragged-level coin
/// zeta_k of any stack. The lookup gamma may come before the bind. Shape only, no secret.
#[derive(Debug, Default)]
pub struct FtBindOrder {
    written: bool,
    bound: bool,
}

impl FtBindOrder {
    /// c, d of every stack are written (from the device seed) into the slot.
    pub fn blinds_written(&mut self) {
        self.written = true;
    }

    /// The main root holding the slot is absorbed in the transcript.
    pub fn root_absorbed(&mut self) -> Result<(), String> {
        if !self.written {
            return Err("TranscriptOrder: the main root was absorbed before the FT blinds c, d were written".into());
        }
        self.bound = true;
        Ok(())
    }

    /// Call before drawing zeta_k. Refused by name when c, d are not bound.
    pub fn before_zeta_k(&self) -> Result<(), String> {
        if !self.bound {
            return Err("TranscriptOrder: FT blind c, d not bound before zeta_k".into());
        }
        Ok(())
    }
}

/// The caller of [`FtBindOrder`]: wraps the layer chain, notes the absorb of the main root and
/// refuses the first squeeze under the zeta_k tag when c, d are not bound (the fault is kept and
/// read by `finish`, a squeeze cannot return an error). Forwards every event. `tx_state` is
/// `None`, so a device loop cannot run past it unseen. Shape only, no secret.
pub struct FtBindChain<'a, F: FsChain> {
    inner: &'a mut F,
    order: FtBindOrder,
    main_root: Tag,
    zeta: Tag,
    fault: Option<String>,
    zeta_squeezes: usize,
}

impl<'a, F: FsChain> FtBindChain<'a, F> {
    pub fn new(inner: &'a mut F, main_root: Tag, zeta: Tag) -> Self {
        FtBindChain { inner, order: FtBindOrder::default(), main_root, zeta, fault: None, zeta_squeezes: 0 }
    }

    /// c, d of every stack are in the slot (device scatter done), before the root is absorbed.
    pub fn blinds_written(&mut self) {
        self.order.blinds_written();
    }

    /// The first order fault, if any.
    pub fn fault(&self) -> Option<&str> {
        self.fault.as_deref()
    }

    /// Ok with the number of zeta_k squeezes checked (nonzero), or the first fault by name.
    pub fn finish(self) -> Result<usize, String> {
        if let Some(e) = self.fault {
            return Err(e);
        }
        if self.zeta_squeezes == 0 {
            return Err("TranscriptOrder: no zeta_k squeeze was checked".into());
        }
        Ok(self.zeta_squeezes)
    }
}

impl<F: FsChain> FsChain for FtBindChain<'_, F> {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        if tag == self.main_root {
            if let Err(e) = self.order.root_absorbed() {
                self.fault.get_or_insert(e);
            }
        }
        self.inner.absorb(tag, payload);
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        if tag == self.zeta {
            self.zeta_squeezes += 1;
            if let Err(e) = self.order.before_zeta_k() {
                self.fault.get_or_insert(e);
            }
        }
        self.inner.squeeze_coords(tag, k)
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        self.inner.index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.inner.digest()
    }
}

/// One masked unit of a layer: its instance number and the mask degree `d'` of every round.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    pub inst: u32,
    pub degs: Vec<usize>,
}

/// The mask space of layer `l` (d0 D7): `0` is `O_end`, `1 + l` is layer `l`.
pub fn layer_space(layer: u32) -> u32 {
    1 + layer
}

// ---- Stage B.2 backward mask spaces (spec B2 2.3, P0-3) and layer slot offsets (2.4, P0-4)

/// Layers a backward space allocator covers: `l < 256`.
pub const BWD_MAX_LAYERS: u32 = 256;
pub const BWD_LAYER_BLOCKS_BASE: u32 = 1024;
pub const BWD_LAYER_SCALARS_BASE: u32 = 1536;
pub const BWD_HEAD_SPACE: u32 = 2048;
pub const BWD_BRIDGE_SPACE: u32 = 2049;
pub const BWD_GAIN_SPACE: u32 = 2050;
pub const BWD_WDS_SPACE: u32 = 2051;
pub const BWD_DS_BLOCKS_SPACE: u32 = 2052;
pub const BWD_DS_SCALARS_SPACE: u32 = 2053;
pub const NAME_BWD_SPACE: &str = "backward mask space: layer outside 0..256";
pub const NAME_MASK_REUSE: &str = "mask words drawn twice (domain, space, instance)";

// forward spaces are 0, 1..=256 and 0x7FFF_0001; the backward ones sit between
const _: () = assert!(BWD_MAX_LAYERS < BWD_LAYER_BLOCKS_BASE);
const _: () = assert!(BWD_LAYER_BLOCKS_BASE + BWD_MAX_LAYERS <= BWD_LAYER_SCALARS_BASE);
const _: () = assert!(BWD_LAYER_SCALARS_BASE + BWD_MAX_LAYERS <= BWD_HEAD_SPACE);
const _: () = assert!(BWD_DS_SCALARS_SPACE < HEAD_PORT_LAYER);

/// The kinds of backward mask draws; each has its own space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BwdSpaceKind {
    LayerBlocks(u32),
    LayerScalars(u32),
    Head,
    Bridge,
    Gain,
    WdsBwd,
    DsBlocks,
    DsScalars,
}

/// The mask space of a backward draw: `1024 + l`, `1536 + l`, `2048 ..= 2053`. Refused by name
/// for a layer at or past [`BWD_MAX_LAYERS`].
pub fn bwd_space(kind: BwdSpaceKind) -> Result<u32, String> {
    let layer = |base: u32, l: u32| {
        if l < BWD_MAX_LAYERS {
            Ok(base + l)
        } else {
            Err(format!("{NAME_BWD_SPACE}: {kind:?}"))
        }
    };
    match kind {
        BwdSpaceKind::LayerBlocks(l) => layer(BWD_LAYER_BLOCKS_BASE, l),
        BwdSpaceKind::LayerScalars(l) => layer(BWD_LAYER_SCALARS_BASE, l),
        BwdSpaceKind::Head => Ok(BWD_HEAD_SPACE),
        BwdSpaceKind::Bridge => Ok(BWD_BRIDGE_SPACE),
        BwdSpaceKind::Gain => Ok(BWD_GAIN_SPACE),
        BwdSpaceKind::WdsBwd => Ok(BWD_WDS_SPACE),
        BwdSpaceKind::DsBlocks => Ok(BWD_DS_BLOCKS_SPACE),
        BwdSpaceKind::DsScalars => Ok(BWD_DS_SCALARS_SPACE),
    }
}

/// The 2 PRF domains a mask word comes from: `fasr.sc.mask.v1` (round blocks) and
/// `fasr.zf.scal.v1` (home scalars).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MaskDomain {
    Sc,
    Scal,
}

/// Every `(domain, space, instance)` a proof draws, each at most once (P0-3 audit). The
/// instance is the unit of a block draw or the group `q` of a scalar draw.
#[derive(Clone, Debug, Default)]
pub struct MaskAudit {
    seen: std::collections::BTreeSet<(MaskDomain, u32, u32)>,
}

impl MaskAudit {
    /// Record 1 draw; a triple drawn before is refused by name.
    pub fn draw(&mut self, d: MaskDomain, space: u32, inst: u32) -> Result<(), String> {
        if !self.seen.insert((d, space, inst)) {
            return Err(format!("{NAME_MASK_REUSE}: ({d:?}, {space}, {inst})"));
        }
        Ok(())
    }
    /// Draws recorded so far.
    pub fn draws(&self) -> usize {
        self.seen.len()
    }
}

/// End of the forward port round frames in a Nano layer's R-B: 396 rounds x 32 [D].
pub const FWD_RB_END_NANO: u64 = 12_672;
/// First R-B cell of the backward port frames of every layer (round 396 at Nano).
pub const BWD_RB_BASE: u64 = 12_672;
/// Rounds of the 103 backward port units of a Nano layer [D].
pub const BWD_RB_ROUNDS_NANO: u64 = 892;
/// End of the backward port frames at Nano: 41,216.
pub const BWD_RB_END_NANO: u64 = BWD_RB_BASE + ROUND_FRAME * BWD_RB_ROUNDS_NANO;
/// Forward port home scalar groups of a Nano layer (`finals_per_layer_for(4, 1)`).
pub const FWD_RS_GROUPS_NANO: u32 = 60;
/// First R-S group of the backward home scalars of every layer.
pub const BWD_RS_BASE_GROUP: u32 = 60;
/// Backward home scalar groups of a Nano layer at `l >= 1`: 192 + 34 + 13 + 2 + 4 + 4 [D].
pub const BWD_RS_GROUPS_NANO: u32 = 249;
/// End group of the backward home scalars (exclusive): 309.
pub const BWD_RS_END_GROUP_NANO: u32 = BWD_RS_BASE_GROUP + BWD_RS_GROUPS_NANO;
const _: () = assert!(BWD_RB_BASE % ROUND_FRAME == 0);
const _: () = assert!(FWD_RB_END_NANO <= BWD_RB_BASE);
const _: () = assert!(BWD_RB_END_NANO <= R_B_START + R_B_CELLS);
const _: () = assert!(FWD_RS_GROUPS_NANO <= BWD_RS_BASE_GROUP);
const _: () = assert!(R_S_START + 4 * BWD_RS_END_GROUP_NANO as u64 <= R_S_START + R_S_CELLS);

/// First cell of backward port round `round` of a layer (a 32-cell frame in R-B). Refused by
/// name past R-B.
pub fn bwd_rb_frame(round: u64) -> Result<u64, String> {
    let at = round.checked_mul(ROUND_FRAME).and_then(|c| c.checked_add(BWD_RB_BASE));
    match at {
        Some(c) if c + ROUND_FRAME <= R_B_START + R_B_CELLS => Ok(R_B_START + c),
        _ => Err(format!("layer mask slot overflow: backward round {round} past region R-B")),
    }
}

/// Cell `t` of backward home scalar group `q` of a layer: group `BWD_RS_BASE_GROUP + q` of R-S.
pub fn bwd_rs_cell(q: u64, t: u64) -> Result<u64, String> {
    scal_cell(BWD_RS_BASE_GROUP as u64 + q, t)
}

/// The cells of layer `layer`'s mask slot, as `(slot start, cells)` where `cells` has
/// `LAYER_SLOT_CELLS` entries and the slot cell `start + i` is `cells[i]`. `mask_words(space,
/// inst, n)` returns the `n` mask words of counters `0..n` (the device kernel in the route, the
/// CPU reference in tests); the words are zeroed here after use. `groups` are the scalar groups
/// (D14, R-S at `4 q`), `ftsc` the FT child scalar groups (R-F at `4 (4 V_f + 4 v + h)`, the
/// caller indexes them), `ft` the R-C content laid out by `ftbl_frames` and `ftbl_cell`. Refused
/// by name: 'layer data reaches the mask slot', a region overflow, a degree off the table, a word
/// count that is not 3 (sum (d' + 1)).
pub fn layer_slot_cells(
    layer: u32,
    log_n: u32,
    log_m: u32,
    data_end: u64,
    units: &[Unit],
    groups: &[[u64; 4]],
    ftsc: &[[u64; 4]],
    ft: &[u64],
    mask_words: &mut dyn FnMut(u32, u32, u64) -> Result<Vec<u64>, String>,
) -> Result<(u64, Vec<u64>), String> {
    let (start, _) = layer_mask_slot(log_n, log_m, data_end)?;
    let round_degs: Vec<usize> = units.iter().flat_map(|u| u.degs.iter().copied()).collect();
    let plan = plan_slot(&round_degs, groups.len() as u64, ftsc.len() as u64, ft.len() as u64)?;
    let mut cells = vec![0u64; LAYER_SLOT_CELLS as usize];
    let mut g = 0usize;
    for u in units {
        let n = 3 * coeff_start(&u.degs, u.degs.len());
        let mut words = mask_words(layer_space(layer), u.inst, n)?;
        if words.len() as u64 != n {
            return Err(format!("layer mask slot: unit {} got {} mask words, wants {n}", u.inst, words.len()));
        }
        for (j, &d) in u.degs.iter().enumerate() {
            let base = plan.blocks[g + j] as usize;
            for e in 0..=d {
                for t in 0..3 {
                    cells[base + cell_in_block(d, e, t)?] = words[mask_counter(&u.degs, j, e, t)? as usize];
                }
            }
        }
        g += u.degs.len();
        words.fill(0);
        std::hint::black_box(&words);
    }
    for (i, grp) in groups.iter().enumerate() {
        cells[plan.groups_start as usize + 4 * i..][..4].copy_from_slice(grp);
    }
    for (i, grp) in ftsc.iter().enumerate() {
        cells[plan.ftsc_start as usize + 4 * i..][..4].copy_from_slice(grp);
    }
    cells[plan.ft_start as usize..][..ft.len()].copy_from_slice(ft);
    Ok((start, cells))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_slot_sits_at_the_v1_address_at_31_and_moves_with_log_n() {
        let (s, e) = layer_mask_slot(31, 6, 1_646_395_392).unwrap();
        assert_eq!((s, e), (2_146_435_072, 2_146_959_360));
        assert_eq!(s >> 19, 4094);
        // 1x128x1: main (26, 6), data end 50,671,616 (measured), slot above it
        let (s, e) = layer_mask_slot(26, 6, 50_671_616).unwrap();
        assert_eq!((s, e), (66_060_288, 66_584_576));
        assert!(50_671_616 < s);
        // clear of the pad sub-cube by 393,216 cells (v7 D15, D17) at every log_n
        for log_n in 21..=40u32 {
            let (_, e) = layer_mask_slot(log_n, 6, 0).unwrap();
            assert_eq!((1u64 << log_n) - (2048 << 6) - e, 393_216);
        }
    }

    #[test]
    fn data_end_one_above_the_bound_is_refused_by_name_and_the_bound_builds() {
        for log_n in [21u32, 26, 31] {
            let bound = (1u64 << log_n) - (1 << 20);
            assert!(layer_mask_slot(log_n, 6, bound).is_ok());
            let e = layer_mask_slot(log_n, 6, bound + 1).unwrap_err();
            assert!(e.contains("layer data reaches the mask slot"), "{e}");
        }
    }

    #[test]
    fn small_oracle_and_big_pad_are_refused_by_name() {
        assert!(layer_mask_slot(20, 6, 0).unwrap_err().contains("no room"));
        assert!(layer_mask_slot(31, 11, 0).unwrap_err().contains("pad sub-cube"));
        assert_eq!((slot_base_checked(19), slot_base_checked(64)), (None, None));
        assert_eq!((slot_base_checked(20), slot_base_checked(31)), (Some(0), Some(2_146_435_072)));
    }

    #[test]
    fn regions_tile_the_slot_and_the_v5_bound_fits_each_region() {
        assert_eq!(R_B_START + R_B_CELLS, R_S_START);
        assert_eq!(R_S_START + R_S_CELLS, R_F_START);
        assert_eq!(R_F_START + R_F_CELLS, R_C_START);
        assert_eq!(R_C_START + R_C_CELLS, LAYER_SLOT_CELLS);
        // d0 D17 v5: rounds bound 7,152 + 3,723 = 10,875 (exact 10,052) x 32 = 348,000; groups
        // 6,666 + 800 + 33 = 7,499 x 4 = 29,996; FT child span 3,456 = 864 x 4; R-C 8 x 1,008 = 8,064;
        // total 389,516 of 524,288
        let degs = vec![4usize; 7_152 + 3_723];
        let p = plan_slot(&degs, 7_499, 864, 8_064).unwrap();
        assert_eq!(32 * degs.len() as u64 + 4 * 7_499 + 4 * 864 + 8_064, 389_516);
        assert!(p.blocks.windows(2).all(|w| w[1] - w[0] == 32));
        assert_eq!(p.blocks[10_874] + 32, 348_000);
        assert!(plan_slot(&vec![4usize; 10_052], 7_499, 864, 8_064).is_ok());
        assert_eq!((p.groups_start, p.ftsc_start, p.ft_start), (393_216, 458_752, 491_520));
        // each region refuses 1 cell more, by name
        let max_rounds = (R_B_CELLS / 32) as usize;
        assert!(plan_slot(&vec![2usize; max_rounds], 0, 0, 0).is_ok());
        for (a, b, c, d, r) in [
            (max_rounds + 1, 0, 0, 0, "R-B"),
            (0, R_S_CELLS / 4 + 1, 0, 0, "R-S"),
            (0, 0, R_F_CELLS / 4 + 1, 0, "R-F"),
            (0, 0, 0, R_C_CELLS + 1, "R-C"),
        ] {
            let e = plan_slot(&vec![2usize; a], b, c, d).unwrap_err();
            assert!(e.contains("layer mask slot overflow") && e.contains(r), "{e}");
        }
        assert!(plan_slot(&[2], R_S_CELLS / 4, R_F_CELLS / 4, R_C_CELLS).is_ok());
    }

    #[test]
    fn a_round_takes_its_32_cell_frame_and_a_bad_degree_is_refused() {
        let p = plan_slot(&[2, 4, 3, 2], 1, 1, 0).unwrap();
        assert_eq!(p.blocks, vec![0, 32, 64, 96]);
        assert!(plan_slot(&[2, 8], 0, 0, 0).unwrap_err().contains("round 1"));
    }

    #[test]
    fn ft_frames_pack_by_decreasing_size_and_cells_are_injective() {
        // 6 stacks 2^9 .. 2^4: 8 x 1,008 = 8,064 cells (d0 D17 R-C)
        let ks = [4u32, 9, 5, 6, 7, 8];
        let off = ftbl_frames(&ks).unwrap();
        assert_eq!(off[1], 0); // k 9 first: 4,096 cells
        assert_eq!(off[5], 4_096); // k 8: 2,048
        assert_eq!(off[4], 6_144);
        assert_eq!(off[3], 7_168);
        assert_eq!(off[2], 7_680);
        assert_eq!(off[0], 7_936);
        assert_eq!(off[0] + 8 * 16, 8_064);
        // equal sizes keep stack order
        assert_eq!(ftbl_frames(&[5, 5, 5]).unwrap(), vec![0, 256, 512]);
        // every (u, w, t) lands in its own cell of the frame; t = 3 is the top quarter
        let (k, f) = (5u32, 256u64);
        let mut seen = std::collections::HashSet::new();
        for u in 0..1u64 << k {
            for w in 0..2 {
                for t in 0..4 {
                    let c = ftbl_cell(f, k, u, w, t).unwrap();
                    assert!((f..f + 8 * 32).contains(&c));
                    assert!(seen.insert(c));
                    if t == 3 {
                        assert!(c >= f + 6 * 32);
                    }
                }
            }
        }
        assert_eq!(seen.len(), 256);
        assert!(ftbl_cell(f, k, 32, 0, 0).is_err() && ftbl_cell(f, k, 0, 2, 0).is_err());
        // too many cells for the region, and a size too big, are refused by name
        let e = ftbl_frames(&[9; 9]).unwrap_err();
        assert!(e.contains("layer mask slot overflow") && e.contains("R-C"), "{e}");
        assert!(ftbl_frames(&[21]).unwrap_err().contains("has no frame"));
    }

    fn kseed() -> [u8; 32] {
        core::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3))
    }

    #[test]
    fn layer_slot_holds_every_mask_word_at_its_cell_and_nothing_else() {
        use super::super::msc_prove::mask_value_in;
        let key = kseed();
        let units = vec![
            Unit { inst: 3, degs: vec![2, 2, 3, 2] },
            Unit { inst: 9, degs: vec![4, 3, 2] },
        ];
        let groups = [[1u64, 2, 3, 4], [5, 6, 7, 8]];
        let ftsc = [[21u64, 22, 23, 24]];
        let ft = [11u64, 12, 13];
        let mut calls = 0;
        let mut prov = |space: u32, inst: u32, n: u64| -> Result<Vec<u64>, String> {
            calls += 1;
            assert_eq!(space, 6, "layer 5 is space 6");
            Ok((0..n).map(|c| mask_value_in(&key, space, inst, c)).collect())
        };
        let (start, cells) = layer_slot_cells(5, 26, 6, 50_671_616, &units, &groups, &ftsc, &ft, &mut prov).unwrap();
        assert_eq!(calls, 2);
        assert_eq!(start, 66_060_288);
        let degs: Vec<usize> = units.iter().flat_map(|u| u.degs.clone()).collect();
        let plan = plan_slot(&degs, 2, 1, 3).unwrap();
        assert_eq!(cells.len() as u64, LAYER_SLOT_CELLS);
        let mut labelled = std::collections::HashSet::new();
        let mut g = 0;
        for u in &units {
            for (j, &d) in u.degs.iter().enumerate() {
                for e in 0..=d {
                    for t in 0..3 {
                        let at = plan.blocks[g + j] as usize + cell_in_block(d, e, t).unwrap();
                        let c = mask_counter(&u.degs, j, e, t).unwrap();
                        assert_eq!(cells[at], mask_value_in(&key, 6, u.inst, c), "inst {} j {j} e {e} t {t}", u.inst);
                        assert!(labelled.insert(at), "cell {at} used twice");
                    }
                }
            }
            g += u.degs.len();
        }
        // 3 (d' + 1) labelled cells per round: 9+9+12+9 + 15+12+9
        assert_eq!(labelled.len(), 75);
        // the 3 scalar-class regions hold exactly what was given; every other cell is 0
        let mut given = labelled.clone();
        for (i, v) in [1u64, 2, 3, 4, 5, 6, 7, 8].iter().enumerate() {
            assert_eq!(cells[R_S_START as usize + i], *v);
            given.insert(R_S_START as usize + i);
        }
        for (i, v) in [21u64, 22, 23, 24].iter().enumerate() {
            assert_eq!(cells[R_F_START as usize + i], *v);
            given.insert(R_F_START as usize + i);
        }
        for (i, v) in [11u64, 12, 13].iter().enumerate() {
            assert_eq!(cells[R_C_START as usize + i], *v);
            given.insert(R_C_START as usize + i);
        }
        for (i, c) in cells.iter().enumerate() {
            if !given.contains(&i) {
                assert_eq!(*c, 0, "unlabelled cell {i}");
            }
        }
    }

    #[test]
    fn ft_blinds_must_be_bound_before_zeta_k() {
        let mut o = FtBindOrder::default();
        assert!(o.before_zeta_k().unwrap_err().contains("TranscriptOrder"));
        assert!(o.root_absorbed().unwrap_err().contains("TranscriptOrder"));
        o.blinds_written();
        // gamma may be drawn here: no check on it; zeta_k still refused until the root is in
        assert!(o.before_zeta_k().is_err());
        o.root_absorbed().unwrap();
        assert!(o.before_zeta_k().is_ok());
    }

    fn bind_chain_run(order: &[&str]) -> Result<usize, String> {
        use crate::fasr_next::field::ChallengeField;
        use crate::goldilocks::Goldilocks3 as Gl3;
        use crate::fasr_next::fs::Blake3Chain;
        use crate::fasr_next::tags::{FT_STACK, LS_GAMMA, LS_ROOT};
        let mut base = Blake3Chain::new(b"ftbind-test", 1, Gl3::FIELD_ID, &[0u8; 32]);
        let mut ch = FtBindChain::new(&mut base, LS_ROOT, FT_STACK);
        for step in order {
            match *step {
                "write" => ch.blinds_written(),
                "root" => ch.absorb(LS_ROOT, &[7u8; 32]),
                "gamma" => drop(Gl3::challenge(&mut ch, LS_GAMMA)),
                "zeta" => drop(Gl3::challenge(&mut ch, FT_STACK)),
                _ => unreachable!(),
            }
        }
        ch.finish()
    }

    #[test]
    fn ft_bind_chain_orders_blind_root_zeta() {
        // the lookup gamma may sit anywhere before the bind
        assert_eq!(bind_chain_run(&["gamma", "write", "root", "zeta", "zeta"]), Ok(2));
        assert_eq!(bind_chain_run(&["write", "gamma", "root", "zeta"]), Ok(1));
        // mutant orders, refused by name
        for bad in [&["write", "zeta", "root"][..], &["root", "write", "zeta"], &["zeta", "write", "root"], &["write", "gamma", "zeta"]] {
            let e = bind_chain_run(bad).unwrap_err();
            assert!(e.contains("TranscriptOrder"), "{bad:?}: {e}");
        }
        // an empty run is not a pass
        assert!(bind_chain_run(&["write", "root"]).unwrap_err().contains("no zeta_k"));
    }

    #[test]
    fn ft_bind_chain_forwards_events_unchanged() {
        use crate::fasr_next::field::ChallengeField;
        use crate::goldilocks::Goldilocks3 as Gl3;
        use crate::fasr_next::fs::Blake3Chain;
        use crate::fasr_next::tags::{FT_STACK, LS_ROOT};
        let mk = || Blake3Chain::new(b"ftbind-fwd", 1, Gl3::FIELD_ID, &[0u8; 32]);
        let (mut a, mut b) = (mk(), mk());
        a.absorb(LS_ROOT, &[9u8; 32]);
        let x = Gl3::challenge(&mut a, FT_STACK);
        let mut w = FtBindChain::new(&mut b, LS_ROOT, FT_STACK);
        w.blinds_written();
        w.absorb(LS_ROOT, &[9u8; 32]);
        let y = Gl3::challenge(&mut w, FT_STACK);
        assert!(x == y && w.tx_state().is_none() && w.digest() == a.digest());
        assert_eq!(w.finish(), Ok(1));
    }

    #[test]
    fn ftbl_value_differs_per_coordinate_column_and_stack() {
        let k = [7u8; 32];
        let a = ftbl_value(&k, 1, 0, 3, 0, 0);
        assert!(a != ftbl_value(&k, 1, 0, 3, 1, 0) && a != ftbl_value(&k, 1, 0, 3, 0, 1));
        assert!(a != ftbl_value(&k, 1, 1, 3, 0, 0) && a != ftbl_value(&k, 2, 0, 3, 0, 0) && a != ftbl_value(&k, 1, 0, 4, 0, 0));
        assert_eq!(a, ftbl_value(&k, 1, 0, 3, 0, 0));
    }

    #[test]
    fn layer_slot_refuses_by_name() {
        let mut ok = |_s: u32, _i: u32, n: u64| -> Result<Vec<u64>, String> { Ok(vec![7; n as usize]) };
        let u = [Unit { inst: 0, degs: vec![2, 2] }];
        let e = layer_slot_cells(0, 26, 6, (1 << 26) - (1 << 20) + 1, &u, &[], &[], &[], &mut ok).unwrap_err();
        assert!(e.contains("layer data reaches the mask slot"), "{e}");
        let mut short = |_s: u32, _i: u32, n: u64| -> Result<Vec<u64>, String> { Ok(vec![7; n as usize - 1]) };
        let e = layer_slot_cells(0, 26, 6, 0, &u, &[], &[], &[], &mut short).unwrap_err();
        assert!(e.contains("mask words"), "{e}");
        let bad = [Unit { inst: 0, degs: vec![2, 9] }];
        assert!(layer_slot_cells(0, 26, 6, 0, &bad, &[], &[], &[], &mut ok).unwrap_err().contains("round 1"));
        let huge = vec![0u64; R_C_CELLS as usize + 1];
        assert!(layer_slot_cells(0, 26, 6, 0, &u, &[], &[], &huge, &mut ok).unwrap_err().contains("overflow"));
    }

    const KAT_V2: &str = include_str!("kat_mglue_mref_v2.txt");

    fn field(line: &str, k: &str) -> String {
        line.split_whitespace().find_map(|w| w.strip_prefix(k)).unwrap_or_else(|| panic!("{k} in {line}")).to_string()
    }

    /// MREF SLOT rows (R-B frames and the 16-cell block in the low 16 cells).
    #[test]
    fn round_frames_equal_the_mref_slot_rows() {
        let mut n = 0;
        for line in KAT_V2.lines().filter(|l| l.starts_with("SLOT ")) {
            let log_n: u32 = field(line, "log_n=").parse().unwrap();
            let (r_i, j): (u64, u64) = (field(line, "R_i=").parse().unwrap(), field(line, "j=").parse().unwrap());
            let frame: u64 = field(line, "frame=").parse().unwrap();
            assert_eq!(round_frame_cell(log_n, r_i, j), frame, "{line}");
            assert_eq!(field(line, "block16_cells="), format!("{}..{}", frame, frame + 15));
            assert_eq!(field(line, "high16_zero="), format!("{}..{}", frame + 16, frame + 31));
            n += 1;
        }
        assert_eq!(n, 8);
    }

    /// MREF SLOTRS rows (R-S) and FTSCGROUP rows (R-F).
    #[test]
    fn scalar_group_cells_equal_the_mref_rows() {
        let (mut ns, mut nf) = (0, 0);
        for line in KAT_V2.lines() {
            if line.starts_with("SLOTRS") {
                let (q, log_n): (u64, u32) = (field(line, "q=").parse().unwrap(), field(line, "log_n=").parse().unwrap());
                let c: u64 = field(line, "group_cell=").parse().unwrap();
                assert_eq!(scal_group_cell(log_n, q), c, "{line}");
                assert_eq!(field(line, "cells="), format!("{}..{}", c, c + 3));
                ns += 1;
            }
        }
        let mut cur: Option<(u64, u64)> = None;
        for line in KAT_V2.lines() {
            if line.starts_with("INST") {
                cur = Some((field(line, "V_f=").parse().unwrap(), 0));
            } else if line.starts_with("FTSCGROUP") {
                let (v_f, _) = cur.unwrap();
                let (v, h): (u64, u64) = (field(line, "v=").parse().unwrap(), field(line, "h=").parse().unwrap());
                let c: u64 = field(line, "group_cell(log_n=31)=").parse().unwrap();
                assert_eq!(ftsc_group_cell(31, v_f, v, h), c, "{line}");
                nf += 1;
            }
        }
        assert_eq!((ns, nf), (4, 24));
    }

    /// MREF RCFRAME rows: frame size `8 x 2^k`, offsets in R-C, `used` total.
    #[test]
    fn ft_frames_equal_the_mref_rows() {
        let (mut n1, mut n2) = (0, 0);
        let rc = slot_base(31) + R_C_START;
        for line in KAT_V2.lines() {
            if line.starts_with("RCFRAME ") {
                let k: u32 = field(line, "k=").parse().unwrap();
                let off = ftbl_frames(&[k]).unwrap();
                assert_eq!(rc + off[0], field(line, "frame_offset(log_n=31)=").parse::<u64>().unwrap(), "{line}");
                assert_eq!(8u64 << k, field(line, "cells=").parse::<u64>().unwrap());
                assert_eq!(8u64 << k, field(line, "used=").parse::<u64>().unwrap());
                n1 += 1;
            } else if line.starts_with("RCFRAMES") {
                let ks: Vec<u32> = field(line, "ks=").split(',').map(|x| x.parse().unwrap()).collect();
                let want: Vec<u64> = field(line, "offsets=").split(',').map(|x| x.parse().unwrap()).collect();
                let got: Vec<u64> = ftbl_frames(&ks).unwrap().iter().map(|o| rc + o).collect();
                assert_eq!(got, want, "{line}");
                let used: u64 = ks.iter().map(|&k| 8u64 << k).sum();
                assert_eq!(used, field(line, "used=").parse::<u64>().unwrap());
                n2 += 1;
            }
        }
        assert_eq!((n1, n2), (6, 2));
    }
}

/// Scalar groups of region R-S (d0 v7 D14, D17): `R_S_CELLS / 4`.
pub const R_S_GROUPS: u64 = R_S_CELLS / 4;

/// Label kind of the home scalar masks (d0 v7 D6 `fasr.zf.scal.v1`), 15 bytes zero padded to 16.
pub const SCAL_KIND: [u8; 16] = *b"fasr.zf.scal.v1\0";

/// Label of coordinate `t` of scalar `q` of the home opening in space `space` (d0 v7 D8: `(a, b, c)
/// = (space s of O, q = index in S_O, t)`): kind || u32 a || u32 b || u64 c, little-endian.
/// Refused by name: `t` not in 0..2.
pub fn scal_label(space: u32, q: u32, t: u32) -> Result<[u8; 32], String> {
    if t > 2 {
        return Err(format!("scalar label: coordinate t {t} not in 0..2"));
    }
    let mut l = [0u8; 32];
    l[..16].copy_from_slice(&SCAL_KIND);
    l[16..20].copy_from_slice(&space.to_le_bytes());
    l[20..24].copy_from_slice(&q.to_le_bytes());
    l[24..].copy_from_slice(&(t as u64).to_le_bytes());
    Ok(l)
}

/// Offset inside the layer slot of cell `t` of scalar group `q` (d0 v7 D14, D17 R-S): `R_S_START +
/// 4 q + t`; `t = 3` is the zero cell. Refused by name: a group past R-S, `t` over 3.
pub fn scal_cell(q: u64, t: u64) -> Result<u64, String> {
    if q >= R_S_GROUPS {
        return Err(format!("layer mask slot overflow: region R-S holds {R_S_GROUPS} scalar groups, got index {q}"));
    }
    if t > 3 {
        return Err(format!("scalar group: cell {t} not in 0..3"));
    }
    Ok(R_S_START + 4 * q + t)
}

#[cfg(test)]
mod scal_tests {
    use super::*;

    const KAT: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/mref2_scal_kat_v2.txt"));

    const GROUPS: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/mref2_scal_group_v1.txt"));

    /// Test-only stand-in value (d0 D5): absent from every non-test build (R-284).
    fn scal_value(seed: &[u8; 32], space: u32, q: u32, t: u32) -> Result<u64, String> {
        let l = scal_label(space, q, t)?;
        let p = 18_446_744_069_414_584_321u128;
        Ok(blake3::keyed_hash(seed, &l).as_bytes().chunks_exact(8).rev().fold(0u128, |acc, c| {
            let limb = u64::from_le_bytes(c.try_into().expect("8 bytes")) as u128;
            ((acc << 64) | limb) % p
        }) as u64)
    }

    fn num(line: &str, k: &str) -> u64 {
        let s = line.split(' ').find_map(|w| w.strip_prefix(k)).unwrap_or_else(|| panic!("{k} in {line}"));
        s.parse().unwrap()
    }
    fn hexs(line: &str, k: &str) -> String {
        line.split(' ').find_map(|w| w.strip_prefix(k)).unwrap_or_else(|| panic!("{k} in {line}")).to_string()
    }
    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// The label bytes and the value of every KAT line of kind fasr.zf.scal.v1.
    #[test]
    fn scal_labels_and_values_equal_the_mref2_kat() {
        let seed: [u8; 32] = core::array::from_fn(|i| i as u8);
        let mut n = 0;
        for line in KAT.lines().filter(|l| l.starts_with("LABEL fasr.zf.scal.v1 ")) {
            let (a, b, c) = (num(line, "a="), num(line, "b="), num(line, "c="));
            let l = scal_label(a as u32, b as u32, c as u32).unwrap();
            assert_eq!(hex(&l), hexs(line, "label="), "{line}");
            let v = scal_value(&seed, a as u32, b as u32, c as u32).unwrap();
            assert_eq!(format!("{v:016x}"), hexs(line, "value="), "{line}");
            n += 1;
        }
        assert_eq!(n, 81);
        println!("SCAL_LIB labels_values_equal={n}");
    }

    /// Every MREF2 SCALGROUP line (filter `SCALGROUP `): cell offsets, zero cell 3, stand-in words.
    #[test]
    fn scal_groups_equal_the_mref2_scalgroup_lines() {
        let seed: [u8; 32] = core::array::from_fn(|i| i as u8);
        let mut n = 0;
        for line in GROUPS.lines().filter(|l| l.starts_with("SCALGROUP ")) {
            let (l, q, off) = (num(line, "l="), num(line, "q="), num(line, "off="));
            let space = 1 + l as u32;
            for t in 0..3u64 {
                assert_eq!(scal_cell(q, t).unwrap(), off + t, "{line}");
                let m = scal_value(&seed, space, q as u32, t as u32).unwrap();
                assert_eq!(format!("{m:016x}"), hexs(line, &format!("m{t}=")), "{line}");
            }
            assert_eq!(scal_cell(q, 3).unwrap(), off + 3, "{line}");
            assert_eq!(num(line, "c3="), 0, "{line}");
            n += 1;
        }
        assert_eq!(n, 838);
        println!("SCAL_LIB scalgroup_lines_equal={n}");
    }

    /// Mutant control: a scal label built with the sc.mask kind differs from every KAT scal line.
    #[test]
    fn a_scal_label_with_the_mask_kind_is_caught_by_the_kat() {
        let mut caught = 0;
        for line in KAT.lines().filter(|l| l.starts_with("LABEL fasr.zf.scal.v1 ")) {
            let mut l = scal_label(num(line, "a=") as u32, num(line, "b=") as u32, num(line, "c=") as u32).unwrap();
            l[..16].copy_from_slice(b"fasr.sc.mask.v1\0");
            if hex(&l) != hexs(line, "label=") {
                caught += 1;
            }
        }
        assert_eq!(caught, 81);
        println!("SCAL_LIB mutant_caught={caught}");
    }

    #[test]
    fn scal_cells_sit_in_r_s_and_refuse_by_name() {
        assert_eq!(scal_cell(0, 0).unwrap(), R_S_START);
        assert_eq!(scal_cell(5, 3).unwrap(), R_S_START + 23);
        assert_eq!(scal_cell(R_S_GROUPS - 1, 3).unwrap(), R_F_START - 1);
        assert_eq!(slot_base(31) + scal_cell(7, 0).unwrap(), scal_group_cell(31, 7));
        assert!(scal_cell(R_S_GROUPS, 0).unwrap_err().contains("region R-S"));
        assert!(scal_cell(0, 4).is_err());
        assert!(scal_label(0, 0, 3).unwrap_err().contains("not in 0..2"));
        // distinct (q, t) give distinct labels and distinct cells
        let mut seen = std::collections::HashSet::new();
        for q in 0..64u32 {
            for t in 0..3u32 {
                assert!(seen.insert(scal_label(2, q, t).unwrap()));
            }
        }
        assert_eq!(seen.len(), 192);
    }
}

/// O_end mask slot (oracle 6, d0 D18): frame stride of 1 round block. The weight blocks use
/// 16 cells each (12,108 x 16 = 193,728), so the O_end frame is NOT the 32-cell layer frame.
pub const OEND_FRAME: u64 = crate::fasr_next::c2p::msc::MSC_BLOCK;
/// Round units of the weight blocks: the head frame starts at the first spare cell after them.
pub const HEAD_ROUND0: u64 = 12_108;
/// Head scalar groups at the O_end slot (PROPOSED size: 539 groups x 4 cells, the D8 (e) bound).
pub const OEND_SCAL_CELLS: u64 = 2_156;
/// Cells of the 39 head round blocks (21 + 18 rounds x 16) that follow the weight blocks.
pub const HEAD_CELLS: u64 = 39 * 16;
const _: () = assert!(OEND_SCAL_CELLS <= crate::fasr_next::c2p::msc::MSC_SLOT_CELLS - 12_108 * 16 - HEAD_CELLS);

/// Cell 0 of the block of proof-wide O_end round unit `u` (oracle 6): `MSC_SLOT_OFFSET + 16 u`.
pub fn oend_round_cell(u: u64) -> u64 {
    crate::fasr_next::c2p::msc::block_offset(u)
}

/// Cell 0 of head round `j` of the head unit whose first head round is `r_i` (R_0 = 0, R_1 = 21).
pub fn head_round_cell(r_i: u64, j: u64) -> u64 {
    oend_round_cell(HEAD_ROUND0 + r_i + j)
}

/// Cell of scalar group `q`, cell `t`, in the top-relative O_end scalar region of `region` cells
/// (d0 D8 (f): `R` OWED, set from the O_end S_O count): `slot end - region + 4 q + t`. Refused by
/// name: a group past the region, `t` over 3, a region that reaches the weight blocks.
pub fn oend_scal_cell(region: u64, q: u64, t: u64) -> Result<u64, String> {
    use crate::fasr_next::c2p::msc::{MSC_SLOT_CELLS, MSC_SLOT_OFFSET};
    let weights_end = oend_round_cell(HEAD_ROUND0);
    if region % 4 != 0 || region > MSC_SLOT_CELLS || MSC_SLOT_OFFSET + MSC_SLOT_CELLS - region < weights_end + HEAD_CELLS {
        return Err(format!("O_end mask slot overflow: scalar region of {region} cells meets the weight blocks or the head frame"));
    }
    if q >= region / 4 {
        return Err(format!("O_end mask slot overflow: scalar region holds {} groups, got index {q}", region / 4));
    }
    if t > 3 {
        return Err(format!("scalar group: cell {t} not in 0..3"));
    }
    Ok(MSC_SLOT_OFFSET + MSC_SLOT_CELLS - region + 4 * q + t)
}

#[cfg(test)]
mod oend_tests {
    use super::*;
    use crate::fasr_next::c2p::msc::{MSC_SLOT_CELLS, MSC_SLOT_OFFSET};

    /// T-E25H-4: head round cells are disjoint from the 12,108 weight blocks and the scalar region.
    #[test]
    fn head_cells_are_disjoint_from_weights_and_scalars() {
        let w_end = MSC_SLOT_OFFSET + 193_728;
        assert_eq!(oend_round_cell(HEAD_ROUND0), w_end);
        let s0 = oend_scal_cell(OEND_SCAL_CELLS, 0, 0).unwrap();
        let mut n = 0;
        for (r_i, k) in [(0u64, 21u64), (21, 18)] {
            for j in 0..k {
                let c = head_round_cell(r_i, j);
                assert!(c >= w_end && c + 16 <= s0, "head block {r_i}+{j} at {c}");
                n += 1;
            }
        }
        assert_eq!(n, 39);
        assert_eq!(head_round_cell(21, 0), head_round_cell(0, 21));
        assert_eq!(head_round_cell(0, 38) + 16 - w_end, 624);
        // plant: the weight frame cell of r_i = 0 overlaps a weight block (control above passes)
        assert!(oend_round_cell(0) < w_end, "plant must land in the weight blocks");
        assert_eq!(MSC_SLOT_OFFSET + MSC_SLOT_CELLS - s0, OEND_SCAL_CELLS);
    }

    #[test]
    fn oend_scalar_cells_refuse_by_name() {
        let last = oend_scal_cell(OEND_SCAL_CELLS, 538, 3).unwrap();
        assert_eq!(last, MSC_SLOT_OFFSET + MSC_SLOT_CELLS - 1);
        assert!(oend_scal_cell(OEND_SCAL_CELLS, 539, 0).unwrap_err().contains("O_end mask slot overflow"));
        assert!(oend_scal_cell(OEND_SCAL_CELLS, 0, 4).is_err());
        assert!(oend_scal_cell(MSC_SLOT_CELLS, 0, 0).unwrap_err().contains("weight blocks"));
        assert_eq!(oend_scal_cell(OEND_SCAL_CELLS, 529, 0).unwrap() % 4, 0);
    }

    /// OEND-SCAL-HEAD-FRAME-GUARD: a region that starts inside the head frame is refused.
    #[test]
    fn oend_scalar_region_refuses_the_head_frame() {
        let w_end = MSC_SLOT_OFFSET + 193_728;
        let ok = MSC_SLOT_CELLS - 193_728 - HEAD_CELLS;
        assert_eq!(MSC_SLOT_OFFSET + MSC_SLOT_CELLS - ok, w_end + HEAD_CELLS);
        assert!(oend_scal_cell(ok, 0, 0).is_ok(), "control: region right after the head frame");
        // plant: starts 100 cells past the weight blocks, so it covers head cells
        let bad = MSC_SLOT_CELLS - 193_728 - 100;
        assert!(MSC_SLOT_OFFSET + MSC_SLOT_CELLS - bad >= w_end);
        assert!(oend_scal_cell(bad, 0, 0).unwrap_err().contains("head frame"));
    }
}

// ---- Head form A (Z2-B, E-32): the head port space at C1b, any shape ----

/// Schedule key of the head port space: no model layer (layers are < 2^16). Label space is 0.
pub const HEAD_PORT_LAYER: u32 = 0x7FFF_0000;
/// First O_end instance of the head units (d0 D18: space 0, instances from 1,330).
pub const HEAD_INST0: u32 = 1330;
/// First O_end home scalar group of the head units (after 528 splits and x0, E-32 1.5).
pub const HEAD_Q0: u32 = 529;
/// Call sites of the head port units, in wire order (unit 0, unit 1).
pub const HEAD_SITE_NAMES: [&str; 2] = ["logit_row_batch", "rowscale_batch"];

/// Where the O_end slot of 1 proof sits and where its head frame starts: `base` and `cells` are
/// the statement layout's MSC slot, `round0` the number of weight rounds (`sum(schedule_ks)`).
/// At 4096x16 this is `(MSC_SLOT_OFFSET, 2^18, 12_108)`; any other shape brings its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadGeo {
    pub base: u64,
    pub cells: u64,
    pub round0: u64,
}

impl HeadGeo {
    /// Cell 0 of head round `j` of the unit whose first head round is `first` (stride 16).
    pub fn round_cell(&self, first: u64, j: u64) -> u64 {
        self.base + OEND_FRAME * (self.round0 + first + j)
    }

    /// Cell `t` of head scalar group `q` in the top-relative region of `OEND_SCAL_CELLS` cells.
    /// Refused by name: a group past the region, `t` over 3, a region that meets the weight
    /// blocks (`head_end` = first head round past the last head block of the proof).
    pub fn scal_cell(&self, head_end: u64, q: u64, t: u64) -> Result<u64, String> {
        let region = OEND_SCAL_CELLS;
        let frame_end = self.base + OEND_FRAME * (self.round0 + head_end);
        if self.cells < region || self.base + self.cells - region < frame_end {
            return Err(format!("O_end mask slot overflow: scalar region of {region} cells meets the head frame"));
        }
        if q >= region / 4 {
            return Err(format!("O_end mask slot overflow: scalar region holds {} groups, got index {q}", region / 4));
        }
        if t > 3 {
            return Err(format!("scalar group: cell {t} not in 0..3"));
        }
        Ok(self.base + self.cells - region + 4 * q + t)
    }

    /// 4096x16 at the trunk constants.
    pub fn record_4096x16() -> Self {
        HeadGeo { base: crate::fasr_next::c2p::msc::MSC_SLOT_OFFSET, cells: crate::fasr_next::c2p::msc::MSC_SLOT_CELLS, round0: HEAD_ROUND0 }
    }
}

#[cfg(test)]
mod head_geo_tests {
    use super::*;

    /// The shape-aware helper equals the fixed 4096x16 functions (old against new).
    #[test]
    fn head_geo_matches_the_fixed_4096x16_functions() {
        let g = HeadGeo::record_4096x16();
        for (r_i, k) in [(0u64, 21u64), (21, 18)] {
            for j in 0..k {
                assert_eq!(g.round_cell(r_i, j), head_round_cell(r_i, j));
            }
        }
        for q in [0u64, 529, 530, 538] {
            for t in 0..4 {
                assert_eq!(g.scal_cell(39, q, t).unwrap(), oend_scal_cell(OEND_SCAL_CELLS, q, t).unwrap());
            }
        }
    }

    #[test]
    fn head_geo_refuses_a_region_inside_the_head_frame() {
        let g = HeadGeo { base: 1000, cells: 4096, round0: 10 };
        assert!(g.scal_cell(3, 0, 0).is_ok());
        assert!(g.scal_cell(3, 539, 0).unwrap_err().contains("O_end mask slot overflow"));
        // plant: a frame so long that it reaches the region
        let far = (4096 - OEND_SCAL_CELLS) / 16 - 10 + 1;
        assert!(g.scal_cell(far, 0, 0).unwrap_err().contains("head frame"));
        assert!(g.scal_cell(far - 1, 0, 0).is_ok(), "control: one round less fits");
    }
}

// ---- Llama Nano 8M (TV M1 sprint spec 1.1, 1.2 B11, 2.5): O_end MSC geometry and the
// ---- oracle-6 slot calculators (shape-only: no secret value is read here)

/// Weight-DS rounds of the Nano forward list: `8 + 8 x 98 + 12` (spec 1.1) [D].
pub const NANO_FWD_WEIGHT_ROUNDS: u64 = 804;
/// Weight-DS rounds of the Nano backward list: `8 x 96 + 12` (spec 1.1, 2.5) [D].
pub const NANO_BWD_WEIGHT_ROUNDS: u64 = 780;
/// `round0` of the head frame at Nano with the backward list: `804 + 780 = 1,584` (B11).
pub const NANO_HEAD_ROUND0_BWD: u64 = NANO_FWD_WEIGHT_ROUNDS + NANO_BWD_WEIGHT_ROUNDS;
/// Head rounds at Nano (21 + 18 as at 1B): an owed count, Lane 2 reads it from the run [I].
pub const NANO_HEAD_ROUNDS: u64 = 39;
/// Backward home scalar groups of 1 Nano M1 proof at O_end: the D-s split
/// pad and the oracle-6 scalars of Lanes 3 and 4 (156 at `L = 8`) [D], with
/// room to spare.
pub const NANO_BWD_SCAL_GROUPS: u64 = 1_024;
/// First cell of the backward scalar region past the slot base: the D-s
/// round blocks end below it, the forward scalar region of
/// [`OEND_SCAL_CELLS`] starts above it.
pub const NANO_BWD_SCAL_REL: u64 = 200_000;
const _: () = assert!(NANO_BWD_SCAL_REL % 4 == 0);
const _: () = assert!(
    NANO_BWD_SCAL_REL + 4 * NANO_BWD_SCAL_GROUPS <= crate::fasr_next::c2p::msc::MSC_SLOT_CELLS - OEND_SCAL_CELLS
);

impl HeadGeo {
    /// The backward scalar region `[lo, hi)` of [`NANO_BWD_SCAL_GROUPS`]
    /// groups from `base + NANO_BWD_SCAL_REL`. Refused by name when it meets
    /// the head frame of `head_end` rounds or the forward scalar region.
    pub fn bwd_scal_region(&self, head_end: u64) -> Result<(u64, u64), String> {
        let lo = self.base + NANO_BWD_SCAL_REL;
        let hi = lo + 4 * NANO_BWD_SCAL_GROUPS;
        let fwd_lo = self.cells.checked_sub(OEND_SCAL_CELLS).map(|c| self.base + c);
        if self.round_cell(head_end, 0) > lo || fwd_lo.is_none_or(|f| hi > f) {
            return Err(format!(
                "O_end mask slot overflow: backward scalar region [{lo}, {hi}) meets the head frame or the forward scalar region"
            ));
        }
        Ok((lo, hi))
    }

    /// Cell `t` of backward scalar group `q`; the refusals of
    /// [`Self::bwd_scal_region`], a group past the region and `t` over 3.
    pub fn bwd_scal_cell(&self, head_end: u64, q: u64, t: u64) -> Result<u64, String> {
        let (lo, _) = self.bwd_scal_region(head_end)?;
        if q >= NANO_BWD_SCAL_GROUPS {
            return Err(format!("O_end mask slot overflow: backward scalar region holds {NANO_BWD_SCAL_GROUPS} groups, got index {q}"));
        }
        if t > 3 {
            return Err(format!("scalar group: cell {t} not in 0..3"));
        }
        Ok(lo + 4 * q + t)
    }
}

impl HeadGeo {
    /// The Nano O_end slot: `base` is the MSC slot's first cell in oracle 6 (see
    /// `c2p::msc::msc_slot_base`), `round0` is 804 forward or 1,584 with `bwd` (B11).
    pub fn nano(base: u64, bwd: bool) -> Self {
        HeadGeo {
            base,
            cells: crate::fasr_next::c2p::msc::MSC_SLOT_CELLS,
            round0: if bwd { NANO_HEAD_ROUND0_BWD } else { NANO_FWD_WEIGHT_ROUNDS },
        }
    }

    /// Cells the weight blocks, `head_end` head rounds and the scalar region take.
    pub fn used_cells(&self, head_end: u64) -> u64 {
        OEND_FRAME * (self.round0 + head_end) + OEND_SCAL_CELLS
    }

    /// Refused by name unless the weight blocks, the head frame and the scalar region fit the
    /// slot (spec 1.1: `1,584 x 16 + 624 + 2,156 = 28,124 <= 2^18`).
    pub fn check_fits(&self, head_end: u64) -> Result<(), String> {
        self.scal_cell(head_end, 0, 0).map(|_| ())
    }
}

/// [`oend_scal_cell`] on a shape's own slot (B11): cell `t` of scalar group `q`, for the MSC
/// slot at `base` with `round0` weight rounds and `head_end` head rounds. Same refusals as
/// [`HeadGeo::scal_cell`].
pub fn oend_scal_cell_geo(base: u64, round0: u64, head_end: u64, q: u64, t: u64) -> Result<u64, String> {
    HeadGeo { base, cells: crate::fasr_next::c2p::msc::MSC_SLOT_CELLS, round0 }.scal_cell(head_end, q, t)
}

/// The dims an oracle-6 slot table derives from (all `log2`; own derivation of 11.4 (c) and
/// spec 2.5, see `c2p_verify::v4::PeGeo` and `c2p::oend::OendGeo` for the other two).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Oracle6Dims {
    pub seq_log: u32,
    pub layers: u32,
    pub vocab_log: u32,
    pub d_log: u32,
    pub ff_log: u32,
    pub dh_log: u32,
    pub qh_log: u32,
    pub kvh_log: u32,
}

impl Oracle6Dims {
    /// Llama Nano 8M at `S = 2^seq_log` and `layers` layers.
    pub const fn nano(seq_log: u32, layers: u32) -> Self {
        Oracle6Dims { seq_log, layers, vocab_log: 12, d_log: 8, ff_log: 10, dh_log: 6, qh_log: 2, kvh_log: 0 }
    }
}

/// A named slot of oracle 6 at a Nano layout (forward slots, then the backward slots).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum O6Slot {
    X0,
    RowscaleMult,
    Msc,
    LogitCol(u32),
    LogitLimbMult,
    RowscaleVec(u32),
    GEmbedding,
    /// `g_{gate,up,down}_l`: `(l, j)` with `j` in 0..3.
    GMlp(u32, u32),
    /// `g_{wq,wo}_l`: `(l, j)` with `j` in 0..2.
    GQo(u32, u32),
    /// `g_{wk,wv}_l`: `(l, j)` with `j` in 0..2.
    GKv(u32, u32),
    /// `g_{attn,mlp}_norm_l`: `(l, j)` with `j` in 0..2.
    GNorm(u32, u32),
    GFinalNorm,
    Tgt,
    /// `drms_dot_i`, `i` in `0 ..= 2 L`.
    DrmsDot(u32),
    /// `ce_denom`: the per-row softmax denominators of the head.
    CeDenom,
    /// Stage B.2 chained slots: `grad_x_l`, `l` in `1 ..= L` (`S x d`).
    GradX(u32),
    /// `dlogits` (`S x V`).
    DLogits,
    /// `normed_final` (`S x d`).
    NormedFinal,
    /// `ce_probs` (`S x V`).
    CeProbs,
}

impl O6Slot {
    /// Public boundary data: the forward slots only (P0-1); every other slot is private.
    pub fn private(self) -> bool {
        !matches!(
            self,
            O6Slot::X0 | O6Slot::RowscaleMult | O6Slot::Msc | O6Slot::LogitCol(_) | O6Slot::LogitLimbMult | O6Slot::RowscaleVec(_)
        )
    }
}

/// `(slots, log_size)` of every slot group in listed order; a group of 0 slots is absent.
/// `bwd`: `None` forward only, `Some(gains)` with the backward slots; `chain` (with `bwd`)
/// the 4 Stage B.2 groups.
fn o6_groups(d: &Oracle6Dims, bwd: Option<bool>, chain: bool) -> [(u64, u32); 19] {
    let l = d.layers as u64;
    let b = bwd.is_some() as u64;
    let g = (bwd == Some(true)) as u64;
    let c = (chain && bwd.is_some()) as u64;
    [
        (1, d.seq_log + d.d_log),
        (1, 19),
        (1, 18),
        (5, d.vocab_log),
        (1, 15),
        (2 * l + 1, d.seq_log),
        (b, d.vocab_log + d.d_log),
        (b * 3 * l, d.d_log + d.ff_log),
        (b * 2 * l, d.qh_log + d.d_log + d.dh_log),
        (b * 2 * l, d.kvh_log + d.d_log + d.dh_log),
        (g * 2 * l, d.d_log),
        (g, d.d_log),
        (b, d.seq_log + d.vocab_log),
        (b * (2 * l + 1), d.seq_log),
        (b, d.seq_log),
        (c * l, d.seq_log + d.d_log),
        (c, d.seq_log + d.vocab_log),
        (c, d.seq_log + d.d_log),
        (c, d.seq_log + d.vocab_log),
    ]
}

/// `(offset, log_size)` of `which` in oracle 6: the cells of every slot that sorts before it
/// (a larger slot, or an equal-size slot of an earlier group), plus its index in its group.
/// `None` if the slot does not exist at `d` and `bwd`. Matches the sorted table of
/// `c2p_verify::v4::boundary_slot_table_opts` (the tests below check it).
pub fn o6_slot(d: &Oracle6Dims, bwd: Option<bool>, which: O6Slot) -> Option<(u64, u32)> {
    o6_slot_ex(d, bwd, false, which)
}

/// [`o6_slot`] with the Stage B.2 chained slots when `chain` (and `bwd`).
pub fn o6_slot_ex(d: &Oracle6Dims, bwd: Option<bool>, chain: bool, which: O6Slot) -> Option<(u64, u32)> {
    let (g, i) = match which {
        O6Slot::X0 => (0, 0),
        O6Slot::RowscaleMult => (1, 0),
        O6Slot::Msc => (2, 0),
        O6Slot::LogitCol(j) => (3, j as u64),
        O6Slot::LogitLimbMult => (4, 0),
        O6Slot::RowscaleVec(i) => (5, i as u64),
        O6Slot::GEmbedding => (6, 0),
        O6Slot::GMlp(l, j) if j < 3 => (7, 3 * l as u64 + j as u64),
        O6Slot::GQo(l, j) if j < 2 => (8, 2 * l as u64 + j as u64),
        O6Slot::GKv(l, j) if j < 2 => (9, 2 * l as u64 + j as u64),
        O6Slot::GNorm(l, j) if j < 2 => (10, 2 * l as u64 + j as u64),
        O6Slot::GFinalNorm => (11, 0),
        O6Slot::Tgt => (12, 0),
        O6Slot::DrmsDot(i) => (13, i as u64),
        O6Slot::CeDenom => (14, 0),
        O6Slot::GradX(l) if l >= 1 => (15, l as u64 - 1),
        O6Slot::DLogits => (16, 0),
        O6Slot::NormedFinal => (17, 0),
        O6Slot::CeProbs => (18, 0),
        _ => return None,
    };
    let groups = o6_groups(d, bwd, chain);
    let (n, log) = groups[g];
    if i >= n {
        return None;
    }
    let before: u64 = groups
        .iter()
        .enumerate()
        .filter(|&(h, &(m, z))| h != g && m > 0 && (z > log || (z == log && h < g)))
        .map(|(_, &(m, z))| m << z)
        .sum();
    Some((before + (i << log), log))
}

/// Cells of oracle 6 in use: the sum of every slot (the census of 11.4 (c) and spec 1.1).
pub fn o6_cells(d: &Oracle6Dims, bwd: Option<bool>) -> u64 {
    o6_cells_ex(d, bwd, false)
}

/// [`o6_cells`] with the Stage B.2 chained slots when `chain`.
pub fn o6_cells_ex(d: &Oracle6Dims, bwd: Option<bool>, chain: bool) -> u64 {
    o6_groups(d, bwd, chain).iter().map(|&(n, z)| n << z).sum()
}

/// First cell of the MSC slot of a Nano layout in oracle 6 (the `base` of [`HeadGeo::nano`]).
pub fn o6_msc_base(d: &Oracle6Dims, bwd: Option<bool>) -> u64 {
    o6_msc_base_ex(d, bwd, false)
}

/// [`o6_msc_base`] with the Stage B.2 chained slots (4,718,592 at Nano `(256, 8)`).
pub fn o6_msc_base_ex(d: &Oracle6Dims, bwd: Option<bool>, chain: bool) -> u64 {
    o6_slot_ex(d, bwd, chain, O6Slot::Msc).expect("msc is in every layout").0
}

#[cfg(test)]
mod nano_tests {
    use super::*;
    use crate::fasr_next::c2p::msc::{msc_slot_base, MSC_SLOT_CELLS};
    use crate::fasr_next::c2p_verify::v4::{boundary_slot_table_opts, PeOpts};

    fn parse(name: &str) -> O6Slot {
        let num = |p: &str| name[p.len()..].parse::<u32>().unwrap();
        match name {
            "x0" => O6Slot::X0,
            "rowscale_mult" => O6Slot::RowscaleMult,
            "msc" => O6Slot::Msc,
            "logit_limb_mult" => O6Slot::LogitLimbMult,
            "g_embedding" => O6Slot::GEmbedding,
            "g_final_norm" => O6Slot::GFinalNorm,
            "tgt" => O6Slot::Tgt,
            "ce_denom" => O6Slot::CeDenom,
            "dlogits" => O6Slot::DLogits,
            "normed_final" => O6Slot::NormedFinal,
            "ce_probs" => O6Slot::CeProbs,
            n if n.starts_with("grad_x_") => O6Slot::GradX(num("grad_x_")),
            n if n.starts_with("logit_col_") => O6Slot::LogitCol(num("logit_col_")),
            n if n.starts_with("rowscale_vec_") => O6Slot::RowscaleVec(num("rowscale_vec_")),
            n if n.starts_with("drms_dot_") => O6Slot::DrmsDot(num("drms_dot_")),
            n if n.starts_with("g_gate_") => O6Slot::GMlp(num("g_gate_"), 0),
            n if n.starts_with("g_up_") => O6Slot::GMlp(num("g_up_"), 1),
            n if n.starts_with("g_down_") => O6Slot::GMlp(num("g_down_"), 2),
            n if n.starts_with("g_wq_") => O6Slot::GQo(num("g_wq_"), 0),
            n if n.starts_with("g_wo_") => O6Slot::GQo(num("g_wo_"), 1),
            n if n.starts_with("g_wk_") => O6Slot::GKv(num("g_wk_"), 0),
            n if n.starts_with("g_wv_") => O6Slot::GKv(num("g_wv_"), 1),
            n if n.starts_with("g_attn_norm_") => O6Slot::GNorm(num("g_attn_norm_"), 0),
            n if n.starts_with("g_mlp_norm_") => O6Slot::GNorm(num("g_mlp_norm_"), 1),
            n => panic!("unknown slot {n}"),
        }
    }

    /// The closed form equals the sorted table of the verifier, slot by slot.
    #[test]
    fn the_calculators_equal_the_verifier_tables() {
        let mut n = 0u64;
        for (s, l) in [(256u32, 1u32), (256, 2), (256, 8), (8192, 8)] {
            let d = Oracle6Dims::nano(s.trailing_zeros(), l);
            for (o, bwd) in [(PeOpts::FWD, None), (PeOpts::M1_BWD, Some(true)), (PeOpts::M1_BWD_C3, Some(false))] {
                let t = boundary_slot_table_opts(s, l, o).unwrap();
                for slot in &t {
                    assert_eq!(o6_slot(&d, bwd, parse(&slot.name)), Some((slot.offset, slot.log_size)), "S {s} L {l} {o:?} {}", slot.name);
                    n += 1;
                }
                assert_eq!(o6_cells(&d, bwd), t.iter().map(|x| 1u64 << x.log_size).sum::<u64>());
                assert_eq!(Some(o6_msc_base(&d, bwd)), msc_slot_base(s, l, bwd));
            }
        }
        assert!(n > 300, "nonzero tested count: {n}");
    }

    /// Stage B.2 (author: Deepak Buddha): the chained calculators equal the
    /// verifier's chained tables, and the private flags agree.
    #[test]
    fn the_chained_calculators_equal_the_verifier_tables() {
        use crate::fasr_next::c2p::msc::msc_slot_base_ex;
        use crate::fasr_next::c2p_verify::v4::PeOptsEx;
        let mut n = 0u64;
        for (s, l) in [(256u32, 1u32), (256, 2), (256, 8), (8192, 8)] {
            let d = Oracle6Dims::nano(s.trailing_zeros(), l);
            for o in PeOptsEx::CHAIN_SETS {
                let bwd = Some(o.pe.gains);
                let t = boundary_slot_table_opts(s, l, o).unwrap();
                for slot in &t {
                    let w = parse(&slot.name);
                    assert_eq!(o6_slot_ex(&d, bwd, true, w), Some((slot.offset, slot.log_size)), "S {s} L {l} {o:?} {}", slot.name);
                    assert_eq!(w.private(), slot.private, "{}", slot.name);
                    n += 1;
                }
                assert_eq!(o6_cells_ex(&d, bwd, true), t.iter().map(|x| 1u64 << x.log_size).sum::<u64>());
                assert_eq!(Some(o6_msc_base_ex(&d, bwd, true)), msc_slot_base_ex(s, l, bwd, true));
            }
        }
        assert!(n > 400, "nonzero tested count: {n}");
        let d = Oracle6Dims::nano(8, 8);
        assert_eq!(o6_msc_base_ex(&d, Some(true), true), 4_718_592);
        assert_eq!(o6_cells_ex(&d, Some(true), true), 13_304_832);
        assert_eq!(o6_slot_ex(&d, Some(true), true, O6Slot::GradX(0)), None, "grad_x_0 is a layer-0 column");
        assert_eq!(o6_slot_ex(&d, Some(true), true, O6Slot::GradX(9)), None);
        assert!(o6_slot_ex(&d, Some(true), true, O6Slot::GradX(8)).is_some());
        assert_eq!(o6_slot_ex(&d, None, true, O6Slot::DLogits), None, "chain needs bwd");
        assert_eq!(o6_slot_ex(&d, Some(true), false, O6Slot::CeProbs), None, "Stage A has no chained slot");
    }

    #[test]
    fn absent_slots_and_out_of_range_indices_are_none() {
        let d = Oracle6Dims::nano(8, 8);
        assert_eq!(o6_slot(&d, None, O6Slot::GEmbedding), None, "no gradient slot forward");
        assert_eq!(o6_slot(&d, None, O6Slot::Tgt), None);
        assert_eq!(o6_slot(&d, Some(false), O6Slot::GFinalNorm), None, "C3 has no gain slots");
        assert_eq!(o6_slot(&d, Some(false), O6Slot::GNorm(0, 0)), None);
        assert_eq!(o6_slot(&d, Some(true), O6Slot::GMlp(8, 0)), None, "layer 8 of 8");
        assert_eq!(o6_slot(&d, Some(true), O6Slot::GMlp(0, 3)), None);
        assert_eq!(o6_slot(&d, Some(true), O6Slot::DrmsDot(17)), None);
        assert!(o6_slot(&d, Some(true), O6Slot::DrmsDot(16)).is_some());
        assert_eq!(o6_slot(&d, None, O6Slot::CeDenom), None, "no ce_denom forward");
        assert_eq!(o6_slot(&d, Some(false), O6Slot::CeDenom).map(|s| s.1), Some(8));
        assert_eq!(o6_slot(&d, None, O6Slot::LogitCol(5)), None);
    }

    /// B11: the Nano head frame and scalar region fit the slot, with the numbers of spec 1.1.
    #[test]
    fn the_nano_head_geometry_fits_the_slot() {
        assert_eq!(NANO_HEAD_ROUND0_BWD, 1_584);
        let d = Oracle6Dims::nano(8, 8);
        let base = o6_msc_base(&d, Some(true));
        assert_eq!(base, 2_621_440);
        let g = HeadGeo::nano(base, true);
        assert_eq!(g.round0, 1_584);
        assert_eq!(g.used_cells(NANO_HEAD_ROUNDS), 1_584 * 16 + 624 + 2_156);
        assert_eq!(g.used_cells(NANO_HEAD_ROUNDS), 28_124);
        assert!(g.check_fits(NANO_HEAD_ROUNDS).is_ok());
        assert_eq!(g.scal_cell(NANO_HEAD_ROUNDS, 538, 3).unwrap(), base + MSC_SLOT_CELLS - 1);
        assert_eq!(g.round_cell(0, 0), base + 16 * 1_584);
        assert_eq!(oend_scal_cell_geo(base, 1_584, 39, 5, 0).unwrap(), g.scal_cell(39, 5, 0).unwrap());
        // forward-only head frame starts at round 804
        let f = HeadGeo::nano(o6_msc_base(&d, None), false);
        assert_eq!((f.base, f.round0), (524_288, 804));
        assert!(f.check_fits(NANO_HEAD_ROUNDS).is_ok());
        // control for the mutant "keep the 1B round0": the head frame lands elsewhere
        let one_b = HeadGeo { base, cells: MSC_SLOT_CELLS, round0: HEAD_ROUND0 };
        assert_ne!(one_b.round_cell(0, 0), g.round_cell(0, 0));
        assert_eq!(one_b.used_cells(39), 12_108 * 16 + 624 + 2_156);
    }

    /// F-12 (author: Deepak Buddha): the Nano backward scalar region holds
    /// 1,024 groups (156 owed), above the head frame and the D-s blocks, below
    /// the forward region.
    #[test]
    fn the_nano_backward_scalar_region_sits_between_the_blocks_and_the_forward_region() {
        let base = o6_msc_base(&Oracle6Dims::nano(8, 8), Some(true));
        let g = HeadGeo::nano(base, true);
        let (lo, hi) = g.bwd_scal_region(NANO_HEAD_ROUNDS).unwrap();
        assert_eq!((lo - base, hi - base), (200_000, 204_096));
        assert!(NANO_BWD_SCAL_GROUPS >= 200, "the F-12 floor of 200 groups");
        let ds_end = g.round_cell(NANO_HEAD_ROUNDS, 0) + 23_696;
        assert!(ds_end <= lo, "the 23,696 D-s block cells end below the region");
        let fwd_lo = g.scal_cell(NANO_HEAD_ROUNDS, 0, 0).unwrap();
        assert_eq!(fwd_lo, base + MSC_SLOT_CELLS - OEND_SCAL_CELLS);
        assert!(hi <= fwd_lo, "below forward group 0");
        let mut cells = std::collections::BTreeSet::new();
        for q in 0..NANO_BWD_SCAL_GROUPS {
            for t in 0..4 {
                let c = g.bwd_scal_cell(NANO_HEAD_ROUNDS, q, t).unwrap();
                assert!(c >= lo && c < hi);
                cells.insert(c);
            }
        }
        assert_eq!(cells.len() as u64, 4 * NANO_BWD_SCAL_GROUPS, "injective");
        assert!(g.bwd_scal_cell(NANO_HEAD_ROUNDS, NANO_BWD_SCAL_GROUPS, 0).unwrap_err().contains("overflow"));
        assert!(g.bwd_scal_cell(NANO_HEAD_ROUNDS, 0, 4).is_err());
        // plant: a head frame that reaches the region by 1 round
        let far = NANO_BWD_SCAL_REL / OEND_FRAME - g.round0 + 1;
        assert!(g.bwd_scal_region(far).unwrap_err().contains("head frame"));
        assert!(g.bwd_scal_region(far - 1).is_ok(), "control: 1 round less fits");
        // plant: a slot whose forward region would overlap the backward region
        let small = HeadGeo { cells: NANO_BWD_SCAL_REL + 4 * NANO_BWD_SCAL_GROUPS, ..g };
        assert!(small.bwd_scal_region(NANO_HEAD_ROUNDS).unwrap_err().contains("forward scalar region"));
        let tiny = HeadGeo { cells: OEND_SCAL_CELLS - 4, ..g };
        assert!(tiny.bwd_scal_region(0).is_err(), "no underflow on a slot smaller than the forward region");
    }
}

/// Stage B.2 spec 2.3 and 2.4 (author: Deepak Buddha): disjoint mask spaces, the mask-reuse
/// audit and the backward layer offsets.
#[cfg(test)]
mod bwd_space_tests {
    use super::*;
    use std::collections::HashSet;

    fn every_bwd_kind() -> Vec<BwdSpaceKind> {
        let mut v = Vec::new();
        for l in 0..BWD_MAX_LAYERS {
            v.push(BwdSpaceKind::LayerBlocks(l));
            v.push(BwdSpaceKind::LayerScalars(l));
        }
        use BwdSpaceKind::*;
        v.extend([Head, Bridge, Gain, WdsBwd, DsBlocks, DsScalars]);
        v
    }

    #[test]
    fn bwd_space_disjoint_from_all_fwd_spaces() {
        let mut all = vec![0u32, layer_space(HEAD_PORT_LAYER)];
        all.extend((0..BWD_MAX_LAYERS).map(layer_space));
        let n_fwd = all.len();
        for k in every_bwd_kind() {
            all.push(bwd_space(k).unwrap());
        }
        let set: HashSet<u32> = all.iter().copied().collect();
        assert_eq!(set.len(), all.len(), "zero collisions over {} spaces", all.len());
        assert_eq!(all.len() - n_fwd, 2 * 256 + 6);
        assert_eq!(bwd_space(BwdSpaceKind::LayerBlocks(0)).unwrap(), 1024);
        assert_eq!(bwd_space(BwdSpaceKind::LayerScalars(255)).unwrap(), 1791);
        assert_eq!(bwd_space(BwdSpaceKind::DsScalars).unwrap(), 2053);
        for k in [BwdSpaceKind::LayerBlocks(256), BwdSpaceKind::LayerScalars(256), BwdSpaceKind::LayerBlocks(u32::MAX)] {
            assert!(bwd_space(k).unwrap_err().starts_with(NAME_BWD_SPACE), "{k:?}");
        }
        // control: the Stage A literal spaces 2..5 are forward layer spaces
        for s in 2..=5u32 {
            assert!(set.contains(&s) && (0..BWD_MAX_LAYERS).any(|l| layer_space(l) == s));
            assert!(every_bwd_kind().iter().all(|&k| bwd_space(k).unwrap() != s));
        }
    }

    /// The draws of 1 Nano chained proof (forward ports, O_end weight DS, head units and every
    /// backward family) are distinct; the Stage A draw at space 2, instance 0 is refused.
    #[test]
    fn prf_mask_audit_zero_reuse() {
        use crate::resident::reduce::masked_port::{finals_per_layer_for, port_unit_count_for};
        let mut a = MaskAudit::default();
        let sp = |k| bwd_space(k).unwrap();
        for l in 0..8u32 {
            for u in 0..port_unit_count_for(4, 1) as u32 {
                a.draw(MaskDomain::Sc, layer_space(l), u).unwrap();
            }
            for q in 0..finals_per_layer_for(4, 1) as u32 {
                a.draw(MaskDomain::Scal, layer_space(l), q).unwrap();
            }
            for u in 0..103 {
                a.draw(MaskDomain::Sc, sp(BwdSpaceKind::LayerBlocks(l)), u).unwrap();
            }
            for q in 0..BWD_RS_GROUPS_NANO + 1 {
                a.draw(MaskDomain::Scal, sp(BwdSpaceKind::LayerScalars(l)), q).unwrap();
            }
        }
        for i in 0..106 {
            a.draw(MaskDomain::Sc, 0, i).unwrap();
        }
        for i in HEAD_INST0..HEAD_INST0 + 2 {
            a.draw(MaskDomain::Sc, 0, i).unwrap();
        }
        let fams = [(BwdSpaceKind::WdsBwd, 105), (BwdSpaceKind::DsBlocks, 142), (BwdSpaceKind::Bridge, 15), (BwdSpaceKind::Gain, 34), (BwdSpaceKind::Head, 7)];
        for (k, n) in fams {
            for i in 0..n {
                a.draw(MaskDomain::Sc, sp(k), i).unwrap();
            }
        }
        for q in 0..27 {
            a.draw(MaskDomain::Scal, sp(BwdSpaceKind::DsScalars), q).unwrap();
        }
        let n = a.draws();
        assert!(n > 3_000, "nonzero tested count: {n}");
        // positive control: Stage A drew backward space 2 from instance 0
        let e = a.draw(MaskDomain::Sc, 2, 0).unwrap_err();
        assert!(e.starts_with(NAME_MASK_REUSE), "{e}");
        assert!(a.draw(MaskDomain::Scal, sp(BwdSpaceKind::DsScalars), 0).is_err());
        assert!(a.draw(MaskDomain::Scal, 2, 1_000).is_ok(), "another instance is fresh");
        assert_eq!(a.draws(), n + 1);
    }

    #[test]
    fn bwd_layer_offsets_follow_the_forward_plan() {
        use crate::resident::reduce::masked_port::finals_per_layer_for;
        assert_eq!(finals_per_layer_for(4, 1) as u32, FWD_RS_GROUPS_NANO);
        let fwd = plan_slot(&vec![2; 396], FWD_RS_GROUPS_NANO as u64, 0, 0).unwrap();
        assert_eq!(fwd.blocks.last().unwrap() + ROUND_FRAME, FWD_RB_END_NANO);
        assert_eq!(bwd_rb_frame(0).unwrap(), BWD_RB_BASE);
        assert!(bwd_rb_frame(0).unwrap() >= FWD_RB_END_NANO, "no overlap with the forward frames");
        assert_eq!(bwd_rb_frame(BWD_RB_ROUNDS_NANO - 1).unwrap() + ROUND_FRAME, 41_216);
        let last = (R_B_CELLS - BWD_RB_BASE) / ROUND_FRAME - 1;
        assert!(bwd_rb_frame(last).is_ok());
        assert!(bwd_rb_frame(last + 1).unwrap_err().contains("R-B"), "plant: 1 round past R-B");
        assert!(bwd_rb_frame(u64::MAX).is_err());
        assert_eq!(bwd_rs_cell(0, 0).unwrap(), R_S_START + 4 * 60);
        assert_eq!(bwd_rs_cell(BWD_RS_GROUPS_NANO as u64 - 1, 3).unwrap() + 1, R_S_START + 4 * 309);
        let fwd_end = R_S_START + 4 * FWD_RS_GROUPS_NANO as u64;
        assert!(bwd_rs_cell(0, 0).unwrap() >= fwd_end, "no overlap with the forward groups");
        assert!(bwd_rs_cell(R_S_GROUPS, 0).is_err());
        assert_eq!(BWD_RB_END_NANO, 41_216);
        assert_eq!(BWD_RS_END_GROUP_NANO, 309);
    }
}
