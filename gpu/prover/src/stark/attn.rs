//! The commit-nothing ATTENTION arguments: `base` (field-generic inner spine),
//! `ext` (extension challenges), `faithful_ext` (the faithful GQA half),
//! `decode_ext` (the faithful GQA decode half), `backward_ext` (attention-core backward).
pub mod backward_ext;
pub mod base;
pub mod decode_ext;
pub mod ext;
pub mod faithful_ext;
