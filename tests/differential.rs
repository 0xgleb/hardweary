//! Differential tests: the same quantity computed by two independent routes,
//! compared.
//!
//! Having three pricing routes is only useful if they are checked against each
//! other, and the interesting part of that check is choosing what "agree" means
//! for each pair. This file collects those choices in one place so they are
//! decisions rather than accidents.
//!
//! # Exact equality is wrong for Monte Carlo
//!
//! A Monte Carlo price is a random variable. It does not converge to the
//! analytic price; it fluctuates around it with a spread the estimator itself
//! reports. Asserting equality between two such estimates -- or between one and
//! an analytic reference -- is asserting that a coin landed on its edge. The
//! correct question is whether the difference is within a stated number of
//! standard errors, which is what `Tolerance::Statistical` expresses, and
//! choosing that number chooses the false-failure rate of the test on purpose.
//!
//! When two estimates each carry their own error, the spread of their
//! difference is the two errors combined in quadrature, not either one alone.
//! `assert_estimates_agree` does that combination so no individual test has to
//! remember it.
//!
//! # The one place exact equality is right
//!
//! `price_sequential` and `price_parallel` are the exception. They compute the
//! same sum, from the same seed, over the same paths; the only thing that
//! differs is which core did which arithmetic. Any difference at all means the
//! parallel version let scheduling leak into either the random stream or the
//! reduction order, and that is precisely the bug the comparison exists to
//! catch. A statistical tolerance there would pass while the bug shipped.
//!
//! # CPU is f64, GPU is f32
//!
//! **Every CPU/GPU comparison in this file is a cross-precision comparison.**
//! The CPU reference path is `f64`. CubeCL's Metal path registers only `f16`,
//! `bf16` and `f32`, and WGSL has no 64-bit float at all, so the GPU path is
//! `f32` and carries roughly seven significant decimal digits. The two can never
//! be equal, and the tolerance has to budget for the `f32` rounding on top of
//! the estimator's own statistical error. Accumulating a million payoffs in
//! `f32` loses precision to cancellation long before the statistical error
//! becomes the binding constraint, so a CPU/GPU disagreement is at least as
//! likely to be a reduction problem as a kernel problem.

use hardweary::compute::cpu;
use hardweary::domain::{
    Dollars, DomainError, EuropeanOption, MarketState, OptionKind, RiskFreeRate, TimeToExpiry,
    Volatility,
};
use hardweary::models::{MonteCarloEstimate, SimulationConfig, black_scholes};
use hardweary::testing::tolerance::Tolerance;

#[cfg(feature = "gpu")]
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
#[cfg(feature = "gpu")]
use hardweary::compute::gpu;

/// The seed every estimator in this file runs under. Comparing two backends is
/// only meaningful if they were handed the same randomness.
const SEED: u64 = 20_240_101;

/// A European payoff depends only on the terminal spot.
const STEPS: usize = 1;

/// Enough paths that the standard error is small relative to the price, few
/// enough that the suite stays runnable.
const PATHS: usize = 100_000;

/// A finer run, used where a test needs two estimates of different quality.
const FINER_PATHS: usize = 400_000;

/// How many standard errors of disagreement to allow.
///
/// Four makes a spurious failure rare enough for a suite that runs constantly.
/// Tightening it to two would fail roughly one run in twenty for no reason,
/// which trains everyone to ignore the suite.
const SIGMAS: f64 = 4.0;

/// The extra relative budget a `f32` GPU result needs on top of its statistical
/// error, standing in for the roughly seven significant digits `f32` carries.
///
/// It is deliberately generous. A tighter budget does not catch more bugs; it
/// catches the same bugs plus the precision the hardware was never going to
/// give.
#[cfg(feature = "gpu")]
const CROSS_PRECISION_RELATIVE_BUDGET: f64 = 1e-4;

/// The Monte Carlo estimate has to sit within its own error of the exact
/// answer. This is the check that says the simulation is pricing the same
/// contract the formula is.
#[test]
#[ignore = "needs models::black_scholes::price and compute::cpu::price_sequential"]
fn analytical_and_cpu_monte_carlo_agree_within_statistical_error() {
    let (option, market) = build_scenario().expect("the scenario is inside the domain");
    let config = SimulationConfig::new(SEED, PATHS, STEPS).expect("the config is valid");

    let reference = black_scholes::price(&option, &market);
    let estimate = cpu::price_sequential(&option, &market, &config);

    assert_estimate_matches_reference(estimate, reference, SIGMAS);
}

/// Two runs at different path counts estimate the same quantity, so they must
/// agree within their combined error. A failure means the estimator's answer
/// depends on how much of it you asked for, which is a bias rather than noise.
#[test]
#[ignore = "needs compute::cpu::price_sequential"]
fn coarse_and_fine_cpu_estimates_agree_within_their_combined_error() {
    let (option, market) = build_scenario().expect("the scenario is inside the domain");
    let coarse_config = SimulationConfig::new(SEED, PATHS, STEPS).expect("the config is valid");
    let fine_config = SimulationConfig::new(SEED, FINER_PATHS, STEPS).expect("the config is valid");

    let coarse = cpu::price_sequential(&option, &market, &coarse_config);
    let fine = cpu::price_sequential(&option, &market, &fine_config);

    assert_estimates_agree(coarse, fine, SIGMAS);
}

/// The one exact comparison in the file.
///
/// This asserts bit-for-bit equality of both the price and the standard error,
/// and it is not being strict for its own sake: the two functions are defined to
/// compute the same sum from the same seed. A difference of one ulp means either
/// that a worker advanced a shared generator, so a path's randomness depends on
/// scheduling, or that the reduction tree depends on how rayon split the work,
/// so floating point non-associativity leaked in. Both are real bugs that a
/// statistical tolerance would hide forever.
#[test]
#[ignore = "needs compute::cpu::price_sequential and compute::cpu::price_parallel"]
fn sequential_and_parallel_agree_bit_for_bit() {
    let (option, market) = build_scenario().expect("the scenario is inside the domain");
    let config = SimulationConfig::new(SEED, PATHS, STEPS).expect("the config is valid");

    let sequential = cpu::price_sequential(&option, &market, &config);
    let parallel = cpu::price_parallel(&option, &market, &config);

    assert_exactly_equal(sequential.price().get(), parallel.price().get(), "price");
    assert_exactly_equal(
        sequential.standard_error(),
        parallel.standard_error(),
        "standard error",
    );
}

/// The cross-precision comparison. See the module docs: this is `f64` against
/// `f32`, so the budget is the statistical error widened by the relative
/// precision `f32` can offer.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs compute::gpu::price_european and compute::cpu::price_sequential, and a GPU"]
fn cpu_and_gpu_agree_within_the_cross_precision_budget() {
    let (option, market) = build_scenario().expect("the scenario is inside the domain");
    let config = SimulationConfig::new(SEED, PATHS, STEPS).expect("the config is valid");
    let device = WgpuDevice::default();

    let host = cpu::price_sequential(&option, &market, &config);
    let accelerated = gpu::price_european::<WgpuRuntime>(&device, &option, &market, &config);

    assert_estimates_agree_across_precisions(host, accelerated, SIGMAS);
}

/// A GPU price must be identical from run to run on the same device, even though
/// it is not identical to the CPU's. Reproducibility is a property of the kernel
/// and the generator, not of the precision.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs compute::gpu::price_european, and a GPU"]
fn gpu_prices_are_reproducible_on_the_same_device() {
    let (option, market) = build_scenario().expect("the scenario is inside the domain");
    let config = SimulationConfig::new(SEED, PATHS, STEPS).expect("the config is valid");
    let device = WgpuDevice::default();

    let first = gpu::price_european::<WgpuRuntime>(&device, &option, &market, &config);
    let second = gpu::price_european::<WgpuRuntime>(&device, &option, &market, &config);

    assert_exactly_equal(first.price().get(), second.price().get(), "price");
}

/// Metal against CUDA -- the half of it that can live in a test.
///
/// A single test process sees one backend: `metal` and `vulkan` are mutually
/// exclusive in cubecl-wgpu, and CUDA needs NVIDIA hardware. There is no way to
/// compute both numbers in one run, so the cross-vendor comparison is a
/// two-machine procedure. Run this on an Apple machine and on an NVIDIA machine
/// and compare each recorded price against the shared analytic reference rather
/// than against each other.
///
/// What this test pins down is the per-machine half: whichever backend is
/// configured must land within the cross-precision budget of the analytic price.
/// If both machines pass, they agree with each other to within twice that
/// budget, which is the strongest statement two independent runs support.
///
/// Record the number it produces in `fixtures/` when you run it, so the
/// comparison has something durable to compare against.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs compute::gpu::price_european and models::black_scholes::price, and a GPU"]
fn configured_gpu_backend_agrees_with_the_analytic_reference() {
    let (option, market) = build_scenario().expect("the scenario is inside the domain");
    let config = SimulationConfig::new(SEED, PATHS, STEPS).expect("the config is valid");
    let device = WgpuDevice::default();

    let reference = black_scholes::price(&option, &market);
    let estimate = gpu::price_european::<WgpuRuntime>(&device, &option, &market, &config);

    let budget = cross_precision_budget(estimate, reference.get(), SIGMAS);
    assert_within(
        Tolerance::Absolute(budget),
        estimate.price().get(),
        reference.get(),
    );
}

/// Asserts two Monte Carlo estimates agree within `sigmas` of their combined
/// standard error.
///
/// The combination is in quadrature -- `hypot` of the two errors -- because the
/// difference of two independent estimators has the sum of their variances.
/// Using either error alone would make the test too strict by roughly the square
/// root of two.
fn assert_estimates_agree(left: MonteCarloEstimate, right: MonteCarloEstimate, sigmas: f64) {
    let tolerance = Tolerance::Statistical {
        standard_error: left.standard_error().hypot(right.standard_error()),
        sigmas,
    };
    assert_within(tolerance, left.price().get(), right.price().get());
}

/// Asserts a Monte Carlo estimate sits within `sigmas` of an exact reference.
///
/// Only the estimate has an error here: the analytic price is deterministic, so
/// the whole budget belongs to the simulation.
fn assert_estimate_matches_reference(
    estimate: MonteCarloEstimate,
    reference: Dollars,
    sigmas: f64,
) {
    let tolerance = Tolerance::Statistical {
        standard_error: estimate.standard_error(),
        sigmas,
    };
    assert_within(tolerance, estimate.price().get(), reference.get());
}

/// Asserts a `f64` estimate and a `f32` estimate agree, budgeting for both.
///
/// The budget is the statistical allowance for each estimate plus a relative
/// allowance for the `f32` result's own precision. Adding them rather than
/// taking the largest is deliberate: all three sources of error are present at
/// once, and a comparison that ignored one would fail for a reason that is not a
/// bug.
#[cfg(feature = "gpu")]
fn assert_estimates_agree_across_precisions(
    host: MonteCarloEstimate,
    accelerated: MonteCarloEstimate,
    sigmas: f64,
) {
    let host_allowance = host.standard_error() * sigmas;
    let budget = cross_precision_budget(accelerated, host.price().get(), sigmas) + host_allowance;
    assert_within(
        Tolerance::Absolute(budget),
        accelerated.price().get(),
        host.price().get(),
    );
}

/// The absolute allowance a `f32` estimate needs against a `f64` reference.
#[cfg(feature = "gpu")]
fn cross_precision_budget(estimate: MonteCarloEstimate, reference: f64, sigmas: f64) -> f64 {
    estimate
        .standard_error()
        .mul_add(sigmas, CROSS_PRECISION_RELATIVE_BUDGET * reference.abs())
}

/// Asserts `actual` is within `tolerance` of `expected`, reporting the budget
/// that was blown rather than only the two numbers.
fn assert_within(tolerance: Tolerance, actual: f64, expected: f64) {
    assert!(
        tolerance.matches(actual, expected),
        "{description}",
        description = tolerance.describe_mismatch(actual, expected)
    );
}

/// Asserts bit-for-bit equality, naming the quantity so a failure says which of
/// the two numbers an estimate carries went wrong.
fn assert_exactly_equal(actual: f64, expected: f64, quantity: &str) {
    assert!(
        Tolerance::Exact.matches(actual, expected),
        "{quantity}: {description}",
        description = Tolerance::Exact.describe_mismatch(actual, expected)
    );
}

/// The single contract and market every comparison in this file runs against.
///
/// At the money and one year out: the case with the most variance for the
/// estimator to fight, and therefore the case where a backend disagreement shows
/// up first.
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
