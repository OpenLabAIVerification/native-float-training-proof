//! Tag strings of spec v1.2.1 sections 2.3, 9.4 and 9.5. The frame kind byte,
//! not the tag, tells an absorb from a squeeze.

use super::fs::Tag;

pub const GLOBAL_STATEMENT: Tag = Tag::new(b"global/statement");
pub const GLOBAL_ROOT_TRACE: Tag = Tag::new(b"global/root_trace");
pub const GLOBAL_CODE_TABLES: Tag = Tag::new(b"global/code_tables");
pub const GLOBAL_HFRACS: Tag = Tag::new(b"global/hfracs");
pub const EXP_DENOM: Tag = Tag::new(b"exp/denom");
pub const EXP_CLAIM: Tag = Tag::new(b"exp/claim");
pub const EXP_SPLIT: Tag = Tag::new(b"exp/split");
pub const EXP_BATCH: Tag = Tag::new(b"exp/batch");

pub const SC_ROUND: Tag = Tag::new(b"sc/round");
pub const SC_FINALS: Tag = Tag::new(b"sc/finals");
pub const SC_SLOT_VALS: Tag = Tag::new(b"sc/slot_vals");
pub const SC_CH: Tag = Tag::new(b"sc/ch");
pub const SC_SLOT_POINT: Tag = Tag::new(b"sc/slot_point");
pub const SC_ZC_POINT: Tag = Tag::new(b"sc/zc_point");
pub const SC_ROW_POINT: Tag = Tag::new(b"sc/row_point");
pub const SC_CLAIM_BATCH: Tag = Tag::new(b"sc/claim_batch");
/// C1a class A (0xF4 only): the clear finals of 1 unit, then its fold challenge.
pub const C1A_VF: Tag = Tag::new(b"c1a/vf");
pub const C1A_FOLD: Tag = Tag::new(b"c1a/fold");

pub const FT_ROOTS: Tag = Tag::new(b"ft/roots");
pub const FT_CHILDREN: Tag = Tag::new(b"ft/children");
pub const FT_BATCH: Tag = Tag::new(b"ft/batch");
pub const FT_LAYER: Tag = Tag::new(b"ft/layer");

pub const LS_ROOT: Tag = Tag::new(b"ls/root");
pub const LS_BATCH: Tag = Tag::new(b"ls/batch");
pub const LS_GAMMA: Tag = Tag::new(b"ls/gamma");
pub const LS_IP_BATCH: Tag = Tag::new(b"ls/ip_batch");

pub const RG_MU: Tag = Tag::new(b"rg/mu");
pub const RG_GAMMA: Tag = Tag::new(b"rg/gamma");

pub const CAST_PARAMS: Tag = Tag::new(b"cast/params");
pub const CAST_CLAIM: Tag = Tag::new(b"cast/claim");
pub const CAST_BATCH: Tag = Tag::new(b"cast/batch");

pub const REQ_PARAMS: Tag = Tag::new(b"req/params");
pub const REQ_CLAIM: Tag = Tag::new(b"req/claim");
pub const REQ_BATCH: Tag = Tag::new(b"req/batch");

pub const LIGERO_QUERY: Tag = Tag::new(b"ligero/query");

pub const MSC_ROOT6: Tag = Tag::new(b"msc/root6");
pub const MSC_MU_T: Tag = Tag::new(b"msc/mu_t");
pub const MSC_EPS: Tag = Tag::new(b"msc/eps");

// v1.4.4 (statement version 4): RSND/v144_rows_b1b2.txt S-T3, B1-T7.
pub const FT_STACK: Tag = Tag::new(b"ft/stack");
pub const FT_STACK_LAM: Tag = Tag::new(b"ft/stack_lam");
pub const FT_UNSTACK: Tag = Tag::new(b"ft/unstack");
pub const CAST_HB1: Tag = Tag::new(b"cast/hb1");
