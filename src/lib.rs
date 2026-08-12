//! A personal learning environment for numerical finance and GPU programming
//! in Rust.
//!
//! # What this crate is
//!
//! The crate models a small slice of derivatives pricing -- European options,
//! a market state, a portfolio -- and then prices it three ways: a closed-form
//! analytic model on the CPU, a Monte Carlo estimator on the CPU (sequential
//! and rayon-parallel), and a Monte Carlo estimator on the GPU through CubeCL.
//! Having the same quantity computed by three independent routes is the point:
//! each one is a check on the others.
//!
//! # Deliberate gaps
//!
//! Every function that embodies a financial or numerical algorithm is a
//! `todo!()` carrying a doc comment that states what belongs there. That is by
//! design, not an oversight: the algorithms are the exercise. The scaffold
//! supplies the types, the module boundaries, the error taxonomy, and the test
//! infrastructure so that the exercise is the mathematics rather than the
//! plumbing.
//!
//! Fully implemented, because they are plumbing rather than exercise:
//! the domain newtypes and their validation, the tolerance helpers in
//! [`testing::tolerance`], the proptest strategies in [`testing::strategies`],
//! and the CubeCL smoke-test kernel in `compute::smoke_test`, which adds two
//! slices element-wise and contains no finance at all.
//!
//! # The precision constraint
//!
//! The CPU reference path is `f64`. The GPU path is `f32`.
//!
//! This is forced by the hardware and by CubeCL's backends: the Metal path
//! registers only `f16`, `bf16` and `f32`, and WGSL has no 64-bit float at all,
//! so there is no `f64` on Apple Silicon GPUs. `f64` exists on the CPU runtime
//! and on Vulkan when the device advertises `shaderFloat64`, neither of which
//! is the common case here.
//!
//! The consequence runs through the whole crate: any comparison between a CPU
//! result and a GPU result is a comparison between an `f64` computation and an
//! `f32` computation. Such a comparison is never an equality. It needs a
//! tolerance budget wide enough to absorb roughly seven significant decimal
//! digits of `f32` precision, plus whatever the algorithm's own error is. See
//! [`testing::tolerance::Tolerance`] for the vocabulary used to express that.
//!
//! # Randomness on the GPU
//!
//! CubeCL ships no in-kernel random number generator. The separate
//! `cubek-random` crate is `f32`-only and its stream depends on launch
//! geometry, which makes a Monte Carlo run irreproducible the moment the cube
//! count changes -- so this crate does not depend on it. The GPU path instead
//! expects a counter-based generator (Philox or Threefry style) whose output is
//! a pure function of the global index and a counter. See the module docs of
//! `compute::gpu` for the shape that generator has to take.

pub mod compute;
pub mod domain;
pub mod models;
pub mod statistics;
pub mod testing;
