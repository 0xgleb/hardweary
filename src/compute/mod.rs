//! Where a computation runs: the CPU, or a GPU through CubeCL.
//!
//! The split is by execution target rather than by algorithm, because the
//! interesting comparisons in this crate are between targets. The same
//! estimate computed sequentially, across rayon workers, and on a GPU should
//! agree -- exactly between the two CPU routes, and within a stated `f32`
//! budget on the GPU.
//!
//! The GPU modules exist only under the `gpu` feature, so a default build and
//! a default `cargo test` have no GPU dependency at all and run anywhere.

pub mod cpu;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "gpu")]
pub mod smoke_test;
