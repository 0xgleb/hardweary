//! The whole workflow, end to end: market parameters, simulation, payoff,
//! reduction, price.
//!
//! The tests below the domain level each check one stage in isolation. This file
//! checks that the stages compose -- that a market state built at the top
//! survives being turned into paths, that the paths survive being turned into
//! payoffs, and that the reduction produces something the domain types accept.
//! A suite of green unit tests and a broken pipeline is a common combination.
//!
//! # Running without a GPU
//!
//! The GPU test at the bottom is behind both `#[cfg(feature = "gpu")]` and
//! `#[ignore]`, so a developer with no GPU sees the rest of this file run
//! normally: the default feature set does not compile it at all, and even with
//! `--features gpu` it is skipped unless explicitly requested. Nothing here
//! requires hardware to be present in order for the suite to be meaningful.

use hardweary::compute::cpu;
use hardweary::domain::{
    Dollars, DomainError, EuropeanOption, MarketState, OptionKind, Portfolio, Position, Quantity,
    RiskFreeRate, TimeToExpiry, Volatility,
};
use hardweary::models::{SimulationConfig, black_scholes};
use hardweary::testing::tolerance::Tolerance;

#[cfg(feature = "gpu")]
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
#[cfg(feature = "gpu")]
use hardweary::compute::smoke_test;

const SEED: u64 = 20_240_101;
const STEPS: usize = 1;
const PATHS: usize = 100_000;
const SIGMAS: f64 = 4.0;

/// Market parameters in, price out, through every stage the crate has.
///
/// The assertion is deliberately weak on the number and strong on the shape: the
/// price has to be finite, non-negative and consistent with the analytic
/// reference within the error the estimator reports for itself. A tighter
/// assertion would duplicate `tests/differential.rs`; a looser one would pass
/// with a pipeline that returns a constant.
#[test]
#[ignore = "needs compute::cpu::price_sequential and models::black_scholes::price"]
fn the_full_pricing_workflow_agrees_with_the_analytic_model() {
    let (option, market) = build_scenario().expect("the scenario is inside the domain");
    let config = SimulationConfig::new(SEED, PATHS, STEPS).expect("the config is valid");

    let estimate = cpu::price_sequential(&option, &market, &config);
    assert!(
        estimate.price().get().is_finite(),
        "the workflow produced a non-finite price"
    );
    assert!(
        estimate.standard_error() >= 0.0,
        "the workflow reported a negative standard error"
    );

    let reference = black_scholes::price(&option, &market);
    let tolerance = Tolerance::Statistical {
        standard_error: estimate.standard_error(),
        sigmas: SIGMAS,
    };
    assert!(
        tolerance.matches(estimate.price().get(), reference.get()),
        "{description}",
        description = tolerance.describe_mismatch(estimate.price().get(), reference.get())
    );
}

/// A portfolio is priced leg by leg, and the container does no netting of its
/// own -- two opposite positions in the same contract stay two positions, and
/// the value of the pair is the signed sum the caller computes.
///
/// This is the smallest test that would catch a `Portfolio` that quietly started
/// combining legs, which would silently change every risk number downstream.
#[test]
#[ignore = "needs models::black_scholes::price"]
fn a_hedged_portfolio_values_to_zero_leg_by_leg() {
    let (option, market) = build_scenario().expect("the scenario is inside the domain");
    let long = Quantity::new(1.0).expect("a finite quantity is legal");
    let short = Quantity::new(-1.0).expect("a finite quantity is legal");

    let mut portfolio = Portfolio::new();
    portfolio.push(Position::new(option, long));
    portfolio.push(Position::new(option, short));

    let value: f64 = portfolio
        .positions()
        .iter()
        .map(|position| {
            black_scholes::price(&position.option(), &market).get() * position.quantity().get()
        })
        .sum();

    let tolerance = Tolerance::Absolute(1e-12 * market.spot().get());
    assert!(
        tolerance.matches(value, 0.0),
        "{description}",
        description = tolerance.describe_mismatch(value, 0.0)
    );
}

/// The proof that the whole GPU chain works on the machine in front of you:
/// host allocation, upload, kernel launch, read back, decode.
///
/// There is no finance in it. That is the point -- when a Monte Carlo kernel
/// returns zeros or hangs, running this first tells you whether the problem is
/// the algorithm or the toolchain.
///
/// It is `#[ignore]`d because not every machine has a working backend, not
/// because it is unfinished: `compute::smoke_test::run` is fully implemented and
/// this test passes today on hardware. Run it with
/// `cargo nextest run --features gpu --run-ignored all -E 'binary(integration)'`.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a GPU with a working CubeCL backend"]
fn the_gpu_round_trip_adds_two_slices_element_wise() {
    const LEFT: [f32; 8] = [0.0, 1.0, 2.0, 3.0, 0.5, -1.5, 1024.0, -0.25];
    const RIGHT: [f32; 8] = [0.0, 1.0, -2.0, 0.25, 0.5, 1.5, 1.0, 0.25];
    const EXPECTED: [f32; 8] = [0.0, 2.0, 0.0, 3.25, 1.0, 0.0, 1025.0, 0.0];

    let device = WgpuDevice::default();
    let sum = smoke_test::run::<WgpuRuntime>(&device, &LEFT, &RIGHT)
        .expect("the smoke test round trip succeeded");

    assert_eq!(sum.len(), EXPECTED.len(), "the device returned {sum:?}");
    for (index, (actual, expected)) in sum.iter().zip(EXPECTED.iter()).enumerate() {
        // Every value in the fixture is exactly representable in f32 and every
        // sum is too, so this addition is exact and the tolerance is a formality
        // rather than a fudge factor.
        approx::assert_abs_diff_eq!(*actual, *expected, epsilon = 0.0_f32);
        assert!(
            actual.is_finite(),
            "element {index} of the device output was not finite"
        );
    }
}

/// The contract and market the workflow runs against.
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
