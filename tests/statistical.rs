//! Tests about the simulation rather than about the price.
//!
//! A Monte Carlo estimator can produce a plausible number for entirely wrong
//! reasons: a generator with a subtly wrong variance, paths that are correlated
//! because two workers shared a stream, a discretisation that drifts. None of
//! those show up as an obviously bad price -- they show up as a price that is
//! slightly, consistently wrong, which is the hardest kind of wrong to notice.
//! The checks here look at the machinery instead of the answer.
//!
//! # What keeps a statistical test from being flaky
//!
//! Two things, together.
//!
//! First, a **fixed seed**. A stochastic test with a random seed fails
//! occasionally by design, and a suite with an occasional unexplained failure is
//! a suite nobody trusts. With the seed pinned, a failure is reproducible and a
//! pass means something.
//!
//! Second, a **tolerance derived from the sample size**, not a hand-picked
//! epsilon. The sample mean of `n` standard normals is not zero; it is a random
//! variable with standard deviation `1/sqrt(n)`. Asserting `mean.abs() < 0.001`
//! is therefore a statement about `n` disguised as a statement about
//! correctness: it passes at a million samples and fails at a thousand, for a
//! generator that is perfectly good in both cases. `Tolerance::Statistical`
//! takes the standard error and a sigma count, which makes the assertion say
//! what it means -- "within four standard errors of the expected value" -- and
//! makes the false-failure rate an explicit choice rather than an accident of
//! whichever epsilon someone typed.
//!
//! Note the two interact. A fixed seed alone would let an arbitrarily tight
//! epsilon pass, which is worse than flaky: it bakes in one particular sample
//! and fails the moment the generator is legitimately improved. A derived
//! tolerance alone would still fail occasionally. Both together give a test that
//! is reproducible and correct for the right reason.
//!
//! # Every test here is ignored
//!
//! The randomness these tests examine does not exist yet. See the reason on each
//! one for what has to be written first.

use hardweary::compute::cpu;
use hardweary::domain::{
    Dollars, DomainError, EuropeanOption, MarketState, OptionKind, RiskFreeRate, TimeToExpiry,
    Volatility,
};
use hardweary::models::{SimulationConfig, black_scholes};
use hardweary::statistics::{Moments, moments, standard_error};
use hardweary::testing::tolerance::Tolerance;

/// The seed every sample in this file is drawn under.
const SEED: u64 = 20_240_101;

/// How many draws the distributional tests inspect.
///
/// Large enough that the standard error of the mean is around a thousandth of
/// the standard deviation, which is tight enough for a wrong variance to be
/// unmissable and loose enough that the test does not take a coffee break.
const SAMPLE_COUNT: usize = 1_000_000;

/// How many standard errors of deviation to allow before calling it a failure.
const SIGMAS: f64 = 4.0;

/// A European payoff depends only on the terminal spot.
const STEPS: usize = 1;

/// The path counts the error-scaling test compares. Each is four times the
/// previous, so the standard error should halve at each step.
const SCALING_PATH_COUNTS: [usize; 3] = [10_000, 40_000, 160_000];

/// The path count the error-bar consistency test runs at: the finest of the
/// scaling counts, where the interval is tightest and the check is hardest.
const ERROR_BAR_PATHS: usize = 160_000;

/// The generator's own quality, checked without any finance in the way.
///
/// A batch of standard normals must have mean near zero and variance near one.
/// "Near" is defined by the sample size, not by taste: see the module docs.
#[test]
#[ignore = "needs a counter-based standard normal generator; see the module docs of compute::gpu"]
fn generated_standard_normals_have_zero_mean_and_unit_variance() {
    let samples = standard_normal_samples(SEED, SAMPLE_COUNT);
    let observed = moments(&samples).expect("a non-empty sample has moments");

    let count = samples.len();
    let mean_standard_error = standard_error(observed.standard_deviation(), count);
    assert_within(
        Tolerance::Statistical {
            standard_error: mean_standard_error,
            sigmas: SIGMAS,
        },
        observed.mean(),
        0.0,
    );

    // For a normal sample the variance estimate has standard error
    // `variance * sqrt(2 / (n - 1))`, which is again a function of the sample
    // size rather than of anyone's taste.
    let variance_standard_error = variance_standard_error(observed, count);
    assert_within(
        Tolerance::Statistical {
            standard_error: variance_standard_error,
            sigmas: SIGMAS,
        },
        observed.variance(),
        1.0,
    );
}

/// The dynamics, checked at the level of the log returns rather than the price.
///
/// A generator can produce beautifully normal numbers and still evolve the
/// underlying wrongly -- a missing term in the drift shifts the mean of the log
/// return without touching its shape. Comparing the empirical moments of the log
/// returns against the theoretical ones catches that; comparing prices does not,
/// because a drift error and a volatility error can offset each other in a
/// single price.
#[test]
#[ignore = "needs a PathGenerator implementation and theoretical_log_return_moments"]
fn terminal_log_returns_match_their_theoretical_moments() {
    let (option, market) = build_scenario().expect("the scenario is inside the domain");
    let log_returns = terminal_log_returns(&market, option.time_to_expiry(), SEED, SAMPLE_COUNT);
    let observed = moments(&log_returns).expect("a non-empty sample has moments");
    let expected = theoretical_log_return_moments(&market, option.time_to_expiry());

    let count = log_returns.len();
    assert_within(
        Tolerance::Statistical {
            standard_error: standard_error(observed.standard_deviation(), count),
            sigmas: SIGMAS,
        },
        observed.mean(),
        expected.mean(),
    );
    assert_within(
        Tolerance::Statistical {
            standard_error: variance_standard_error(observed, count),
            sigmas: SIGMAS,
        },
        observed.variance(),
        expected.variance(),
    );
}

/// The defining property of the method: quadrupling the paths halves the error.
///
/// This is also the best available diagnostic for correlated paths. An estimator
/// whose reported error stops falling at the expected rate is not slow, it is
/// wrong -- the extra paths are not carrying independent information, and the
/// error bar it prints is therefore a lie.
///
/// The tolerance is deliberately loose. The ratio of two sample standard errors
/// is itself noisy, so demanding an exact halving would fail on a correct
/// estimator; a quarter of slack rejects a scaling that has genuinely broken
/// while accepting ordinary sampling noise.
#[test]
#[ignore = "needs compute::cpu::price_sequential"]
fn monte_carlo_standard_error_falls_as_one_over_root_paths() {
    let (option, market) = build_scenario().expect("the scenario is inside the domain");

    let errors: Vec<f64> = SCALING_PATH_COUNTS
        .iter()
        .filter_map(|paths| SimulationConfig::new(SEED, *paths, STEPS).ok())
        .map(|config| cpu::price_sequential(&option, &market, &config).standard_error())
        .collect();
    assert_eq!(
        errors.len(),
        SCALING_PATH_COUNTS.len(),
        "every path count must yield a valid simulation config"
    );

    for pair in errors.windows(2) {
        let (Some(coarse), Some(fine)) = (pair.first(), pair.last()) else {
            continue;
        };
        let ratio = *coarse / *fine;
        assert!(
            (1.5..=2.5).contains(&ratio),
            "quadrupling the paths changed the standard error by a factor of {ratio}, not about 2"
        );
    }
}

/// A price and its error bar have to be consistent with each other: the analytic
/// answer must sit inside the interval the estimator claims for itself.
///
/// A pass here plus a pass on the scaling test above is the strongest statement
/// the suite can make about the estimator without inspecting its internals.
#[test]
#[ignore = "needs models::black_scholes::price and compute::cpu::price_sequential"]
fn the_reported_error_bar_contains_the_analytic_price() {
    let (option, market) = build_scenario().expect("the scenario is inside the domain");
    let config = SimulationConfig::new(SEED, ERROR_BAR_PATHS, STEPS).expect("the config is valid");

    let reference = black_scholes::price(&option, &market);
    let estimate = cpu::price_sequential(&option, &market, &config);

    assert_within(
        Tolerance::Statistical {
            standard_error: estimate.standard_error(),
            sigmas: SIGMAS,
        },
        estimate.price().get(),
        reference.get(),
    );
}

/// The standard normal draws the distributional test inspects.
///
/// TO IMPLEMENT IN THE LIBRARY, NOT HERE. This stub exists so the test above
/// compiles and states what it needs; replace the body with a call to the
/// crate's generator once one exists. Writing the generator in this file would
/// mean the test checks a copy of the code rather than the code.
fn standard_normal_samples(seed: u64, count: usize) -> Vec<f64> {
    todo!("{count} standard normal draws from the stream fixed by seed {seed}")
}

/// The log of each simulated terminal spot over the initial spot.
///
/// TO IMPLEMENT IN THE LIBRARY, NOT HERE. Once a `PathGenerator` exists this
/// becomes a call to `terminal_spots` followed by a map; until then the stub
/// names the dependency.
fn terminal_log_returns(
    market: &MarketState,
    time_to_expiry: TimeToExpiry,
    seed: u64,
    count: usize,
) -> Vec<f64> {
    todo!("{count} log returns of {market:?} over {time_to_expiry:?} from seed {seed}")
}

/// The mean and variance the log return is supposed to have under the model.
///
/// TO IMPLEMENT IN THE LIBRARY, NOT HERE. This is the model's own statement
/// about itself, so it belongs next to the model; a copy of the formula written
/// in the test file would make the test agree with itself rather than with the
/// mathematics.
fn theoretical_log_return_moments(market: &MarketState, time_to_expiry: TimeToExpiry) -> Moments {
    todo!("theoretical log return moments of {market:?} over {time_to_expiry:?}")
}

/// The standard error of a variance estimate from a normal sample.
///
/// Kept here rather than in the library because it is a property of the
/// assertion, not of the estimator: it answers "how far from one may an
/// honest sample variance land", which only a test ever asks.
fn variance_standard_error(observed: Moments, count: usize) -> f64 {
    let Ok(degrees_of_freedom) = u32::try_from(count.saturating_sub(1)) else {
        return f64::INFINITY;
    };
    if degrees_of_freedom == 0 {
        return f64::INFINITY;
    }
    observed.variance() * (2.0 / f64::from(degrees_of_freedom)).sqrt()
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

/// The contract and market the estimator tests run against.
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
