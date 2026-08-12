//! GPU execution of the Monte Carlo estimator through CubeCL.
//!
//! The backend is a type parameter, not a build-time choice: `R: Runtime` is
//! `cubecl::wgpu::WgpuRuntime` on Metal or Vulkan, or
//! `cubecl::cuda::CudaRuntime` on NVIDIA, and the kernel source is the same
//! either way. Start with [`crate::compute::smoke_test`], which proves that
//! round trip works on the machine at hand before any finance is involved.
//!
//! # Everything here is `f32`
//!
//! CubeCL's Metal path registers only `f16`, `bf16` and `f32`, and WGSL has no
//! 64-bit float at all, so there is no `f64` on Apple Silicon GPUs. `f64` is
//! available on the CPU runtime and on Vulkan devices that advertise
//! `shaderFloat64`, and nowhere else that matters here.
//!
//! That single fact shapes the whole comparison. A GPU price computed in `f32`
//! carries roughly seven significant decimal digits, so it cannot equal the
//! `f64` result from [`crate::compute::cpu`] and must not be asserted to.
//! Compare them with a tolerance that budgets for both the `f32` rounding and
//! the estimator's own statistical error -- see
//! [`crate::testing::tolerance::Tolerance`] -- and be aware that accumulating
//! a million payoffs in `f32` loses precision to cancellation long before the
//! statistical error becomes the binding constraint. Reducing in a way that
//! keeps that loss bounded is part of the exercise.
//!
//! # The randomness hook
//!
//! CubeCL provides no in-kernel random number generator, and the separate
//! `cubek-random` crate is not usable here: it is `f32`-only and its stream
//! depends on launch geometry, so the same seed gives different numbers when
//! the cube count changes. Reproducibility across CPU and GPU is a hard
//! requirement of this crate, so that dependency is deliberately absent.
//!
//! What goes here instead is a counter-based generator -- Philox or Threefry
//! in shape -- written as a `#[cube]` function with a signature along the
//! lines of
//!
//! ```text
//! #[cube]
//! fn standard_normal(seed: u32, global_index: u32, counter: u32) -> f32
//! ```
//!
//! whose defining property is that the returned value is a pure function of
//! its arguments. No state, no sequence, no dependence on `CUBE_POS`,
//! `CUBE_DIM` or the order in which threads happen to run. That is what makes
//! path number `n` identical whether it was computed by the sequential CPU
//! loop, by a rayon worker, or by a GPU thread, which in turn is what makes
//! the three backends comparable at all.
//!
//! The generator's own quality is testable without any finance: feed the
//! samples to [`crate::statistics::moments`] and check that a large batch of
//! standard normals has mean near zero and variance near one, and that
//! distinct counters produce uncorrelated streams.

use cubecl::prelude::Runtime;

use crate::domain::{EuropeanOption, MarketState};
use crate::models::{MonteCarloEstimate, SimulationConfig};

/// The Monte Carlo price of a European option computed on the GPU.
///
/// TO IMPLEMENT: the same estimate as
/// [`crate::compute::cpu::price_sequential`], with the per-path work moved
/// into a `#[cube]` kernel. Upload the market and contract parameters, launch
/// enough cubes to cover `config.paths()`, have each thread derive its own
/// randomness from its global index as described in the module docs, reduce
/// the payoffs, read the result back, and convert to `f64` only at the host
/// boundary.
///
/// The result must reproduce the CPU price to within the `f32` and statistical
/// budget for the same [`SimulationConfig`], and must be identical from run to
/// run on the same device.
pub fn price_european<R: Runtime>(
    device: &R::Device,
    option: &EuropeanOption,
    market: &MarketState,
    config: &SimulationConfig,
) -> MonteCarloEstimate {
    let _ = device;
    todo!("price {option:?} under {market:?} on the GPU with {config:?}")
}
