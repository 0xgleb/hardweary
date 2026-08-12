//! Benchmarks for the CubeCL GPU path.
//!
//! # What runs today and what panics
//!
//! The smoke-test benchmarks measure `compute::smoke_test::run`, which is fully
//! implemented, so they report real numbers on any machine with a working
//! backend. The pricing benchmark measures `compute::gpu::price_european`,
//! which is `todo!()`, so it panics. That is the intended state: it is a real
//! measurement target waiting for an implementation, not a placeholder. It is
//! registered as its own criterion group and listed last in `criterion_main!`
//! so that the working measurements complete and print before the panic.
//!
//! The whole file is behind `#[cfg(feature = "gpu")]`, with a no-op `main` for
//! default builds, so `cargo bench` on a machine with no GPU backend compiles
//! and does nothing rather than failing to build.
//!
//! # Why the stages are benchmarked separately
//!
//! A single end-to-end number cannot tell you whether a GPU price is slow
//! because the kernel is slow or because the data spends its life crossing the
//! bus. The stages are measured on their own so the answer is visible:
//!
//! - `cold_first_invocation` -- device plus client construction on a fresh
//!   device value, measured with `iter_batched` so the setup cost is outside
//!   the timed region but the client is built inside it.
//! - `buffer_allocation` -- `client.empty(..)`, device memory with no transfer.
//! - `host_to_device_transfer` -- `client.create_from_slice(..)`, upload only.
//! - `device_to_host_transfer` -- `client.read_one(..)`, download only.
//! - `kernel_execution` -- not separately measurable through the public API
//!   today; see the TODO on `kernel_execution_placeholder`.
//! - `end_to_end` -- the whole `smoke_test::run` call, which is the sum of all
//!   of the above plus launch overhead.
//!
//! # Warm-up, cold starts, and percentiles
//!
//! Criterion warms up before it measures, and it reports the mean of the warm
//! steady state. That is the right number for throughput work and the wrong
//! number for a first call: the first launch on a device pays for shader
//! compilation, pipeline creation and allocator setup, and criterion's warm-up
//! deliberately throws that measurement away. A cold-start figure therefore has
//! to come from a benchmark that reconstructs the client inside the timed
//! region, which is what `cold_first_invocation` does with `iter_batched` --
//! the setup closure produces a fresh device each iteration.
//!
//! Note the honest limit of that: CubeCL caches its client per device, so once
//! any client for the default device exists the "cold" figure measures cache
//! lookup plus whatever per-call setup remains, not a genuinely cold device.
//! The only way to measure a truly cold start is a fresh process, one
//! measurement per process.
//!
//! Criterion also reports a mean and a confidence interval, not tail
//! percentiles. Warm p50/p95/p99 are latency questions rather than throughput
//! questions and belong in a dedicated latency harness that records every
//! individual sample and reports the distribution. This crate does not have one
//! yet; do not read criterion's mean as a p50.

#[cfg(not(feature = "gpu"))]
fn main() {}

#[cfg(feature = "gpu")]
mod gpu_benchmarks {
    use std::hint::black_box;

    use criterion::{BatchSize, Criterion, Throughput, criterion_group};
    use cubecl::prelude::*;
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
    use hardweary::compute::{gpu, smoke_test};
    use hardweary::domain::{
        Dollars, DomainError, EuropeanOption, MarketState, OptionKind, RiskFreeRate, TimeToExpiry,
        Volatility,
    };
    use hardweary::models::SimulationConfig;

    /// The backend every benchmark in this file runs against.
    ///
    /// `gpu` enables `cubecl/wgpu`, so this path exists whichever of `metal`,
    /// `vulkan` or `cuda` is selected on top of it. Swap the alias to
    /// `cubecl::cuda::CudaRuntime` (and the device type below) to measure the
    /// CUDA backend instead; nothing else in the file changes, which is the
    /// property that makes CubeCL worth using.
    type Backend = WgpuRuntime;

    /// How many elements the smoke-test buffers hold.
    ///
    /// Large enough that the launch is not pure overhead, small enough that a
    /// full criterion sample set finishes quickly.
    const ELEMENT_COUNT: usize = 65_536;

    /// The same figure as a `u64`, kept as its own constant so the throughput
    /// line needs no cast. Keep the two in step.
    const ELEMENT_COUNT_AS_U64: u64 = 65_536;

    /// The byte size of one output buffer of [`ELEMENT_COUNT`] `f32` values.
    const OUTPUT_SIZE_IN_BYTES: usize = ELEMENT_COUNT * core::mem::size_of::<f32>();

    fn smoke_test_stages(criterion: &mut Criterion) {
        let left = vec![1.5_f32; ELEMENT_COUNT];
        let right = vec![2.25_f32; ELEMENT_COUNT];

        let mut group = criterion.benchmark_group("gpu_smoke_test_stages");
        group.throughput(Throughput::Elements(ELEMENT_COUNT_AS_U64));

        group.bench_function("cold_first_invocation", |bencher| {
            bencher.iter_batched(
                WgpuDevice::default,
                |device| {
                    let client = <Backend as Runtime>::client(black_box(&device));
                    black_box(client.empty(OUTPUT_SIZE_IN_BYTES))
                },
                BatchSize::PerIteration,
            );
        });

        let device = WgpuDevice::default();
        let client = <Backend as Runtime>::client(&device);

        group.bench_function("buffer_allocation", |bencher| {
            bencher.iter(|| black_box(client.empty(black_box(OUTPUT_SIZE_IN_BYTES))));
        });

        group.bench_function("host_to_device_transfer", |bencher| {
            bencher.iter(|| black_box(client.create_from_slice(f32::as_bytes(black_box(&left)))));
        });

        group.bench_function("device_to_host_transfer", |bencher| {
            bencher.iter_batched(
                || client.create_from_slice(f32::as_bytes(&left)),
                |handle| black_box(client.read_one(black_box(handle)).ok()),
                BatchSize::SmallInput,
            );
        });

        group.bench_function("end_to_end", |bencher| {
            bencher.iter(|| {
                let sum = smoke_test::run::<Backend>(
                    black_box(&device),
                    black_box(&left),
                    black_box(&right),
                );
                black_box(sum.ok())
            });
        });

        group.finish();
    }

    // TODO: kernel execution in isolation.
    //
    // Timing the launch without the transfers needs an entry point that takes
    // device handles rather than host slices -- `smoke_test::run` owns the
    // upload, the launch and the read back, and the `elementwise_add` kernel it
    // launches is private. Once `compute::gpu` exposes a kernel that operates on
    // already-resident buffers, benchmark it here with the buffers created in an
    // `iter_batched` setup closure, and subtract nothing: the difference between
    // this figure and `end_to_end` is the transfer cost, and reporting both is
    // more honest than reporting a derived kernel time.
    //
    // Note also that a CubeCL launch is asynchronous. A benchmark that launches
    // and returns measures submission, not execution; the timed region has to
    // end with something that forces completion, which is what the read back in
    // `end_to_end` does today.

    // TODO: `compute::gpu::price_european` at several path counts.
    //
    // The sweep should mirror `benches/monte_carlo.rs` -- the same path counts,
    // the same `Throughput::Elements(paths)` -- so that the GPU and CPU numbers
    // are directly comparable, and so that the crossover path count, below which
    // the GPU loses to the CPU on launch overhead alone, is readable off the two
    // reports.
    fn pricing(criterion: &mut Criterion) {
        let Ok((option, market)) = build_scenario() else {
            eprintln!("the benchmark scenario is outside the domain; nothing to measure");
            return;
        };
        let Ok(config) = SimulationConfig::new(SEED, PATHS, STEPS) else {
            eprintln!("the benchmark simulation config is invalid; nothing to measure");
            return;
        };
        let device = WgpuDevice::default();

        let mut group = criterion.benchmark_group("gpu_monte_carlo");
        group.throughput(Throughput::Elements(PATHS_AS_U64));
        group.bench_function("price_european", |bencher| {
            bencher.iter(|| {
                black_box(gpu::price_european::<Backend>(
                    black_box(&device),
                    black_box(&option),
                    black_box(&market),
                    black_box(&config),
                ))
            });
        });
        group.finish();
    }

    const SEED: u64 = 20_240_101;
    const STEPS: usize = 1;
    const PATHS: usize = 1_000_000;
    const PATHS_AS_U64: u64 = 1_000_000;

    fn build_scenario() -> Result<(EuropeanOption, MarketState), DomainError> {
        let option = EuropeanOption::new(
            OptionKind::Call,
            Dollars::new(100.0)?,
            TimeToExpiry::new(1.0)?,
        )?;
        let market = MarketState::new(
            Dollars::new(100.0)?,
            Volatility::new(0.2)?,
            RiskFreeRate::new(0.03)?,
        )?;
        Ok((option, market))
    }

    criterion_group!(smoke_test_benches, smoke_test_stages);
    criterion_group!(pricing_benches, pricing);
}

#[cfg(feature = "gpu")]
criterion::criterion_main!(
    gpu_benchmarks::smoke_test_benches,
    gpu_benchmarks::pricing_benches,
);
