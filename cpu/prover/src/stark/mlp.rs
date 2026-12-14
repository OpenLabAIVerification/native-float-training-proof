//! The commit-nothing MLP arguments: `base` (the chained matmul, the
//! differential reference), `ext`, `faithful_ext` (the faithful multi-row half),
//! `backward_ext` (the SwiGLU MLP-block backward).
pub mod backward_ext;
pub mod base;
pub mod ext;
pub mod faithful_ext;
