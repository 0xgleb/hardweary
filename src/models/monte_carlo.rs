//! Monte Carlo pricing of European options.
//!
//! The estimator answers the same question as
//! [`crate::models::black_scholes`] by a completely different route: simulate
//! many terminal spots, take the payoff of each, average, discount. Its answer
//! is a random variable, so it comes with a standard error and is only ever
//! compared against the analytic price within a multiple of that error -- see
//! [`crate::testing::tolerance::Tolerance::Statistical`].
//!
//! The error falls as one over the square root of the path count, which is the
//! defining property of the method and the thing the statistical tests check:
//! quadrupling the paths should roughly halve the standard error. A "faster"
//! estimator that breaks that scaling is not an optimisation, it is a bug.

use core::fmt::{Display, Formatter};

use crate::domain::{Dollars, EuropeanOption, MarketState, TimeToExpiry};

/// How much simulation to do, and with what randomness.
///
/// The seed is part of the configuration rather than ambient state because
/// reproducibility is a hard requirement here: the sequential CPU path, the
/// parallel CPU path and the GPU path are only comparable if a seed pins the
/// same stream of numbers regardless of how the work was divided.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SimulationConfig {
    seed: u64,
    paths: usize,
    steps: usize,
}

impl SimulationConfig {
    /// Parses a configuration, rejecting a run with no paths or no steps.
    pub fn new(seed: u64, paths: usize, steps: usize) -> Result<Self, MonteCarloError> {
        if paths == 0 {
            return Err(MonteCarloError::PathsZero);
        }
        if steps == 0 {
            return Err(MonteCarloError::StepsZero);
        }
        Ok(Self { seed, paths, steps })
    }

    /// The seed that fixes the random stream.
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// How many independent paths to simulate.
    pub const fn paths(&self) -> usize {
        self.paths
    }

    /// How many time steps each path is divided into.
    ///
    /// A European payoff depends only on the terminal spot, so a single step
    /// suffices for it. More steps matter for path-dependent contracts and for
    /// discretisation-error experiments.
    pub const fn steps(&self) -> usize {
        self.steps
    }
}

/// A price together with the uncertainty of the estimate that produced it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MonteCarloEstimate {
    price: Dollars,
    standard_error: f64,
}

impl MonteCarloEstimate {
    /// Parses an estimate, rejecting a standard error that is not finite or is
    /// negative.
    ///
    /// The price needs no check of its own: [`Dollars`] is already finite by
    /// construction, and "an estimate is not negative" is a claim about the
    /// estimator rather than about the amount, so it belongs in the tests that
    /// exercise the estimator.
    pub fn new(price: Dollars, standard_error: f64) -> Result<Self, MonteCarloError> {
        if !standard_error.is_finite() {
            return Err(MonteCarloError::StandardErrorNotFinite {
                value: standard_error,
            });
        }
        if standard_error < 0.0 {
            return Err(MonteCarloError::StandardErrorNegative {
                value: standard_error,
            });
        }
        Ok(Self {
            price,
            standard_error,
        })
    }

    /// The estimated price.
    pub const fn price(&self) -> Dollars {
        self.price
    }

    /// The standard error of that estimate, in the same units as the price.
    pub const fn standard_error(&self) -> f64 {
        self.standard_error
    }
}

/// A source of simulated underlying prices.
///
/// An implementation produces the terminal spots of `config.paths()`
/// independent paths, evolved from `market.spot()` over `time_to_expiry` in
/// `config.steps()` steps, using a stream of randomness fixed by
/// `config.seed()`. The values are raw `f64` rather than [`Dollars`] because
/// this is the hot inner loop and the generator is responsible for keeping them
/// positive by construction.
///
/// The trait exists so that the dynamics are swappable without touching the
/// estimator: lognormal today, stochastic volatility or jumps later. It is
/// also the seam where a variance-reduction scheme (antithetic variates,
/// control variates) belongs, since those change the sample without changing
/// what the sample means.
///
/// Implementations must be pure in the seed: the same [`SimulationConfig`]
/// must yield the same values, in the same order, no matter how many threads
/// or GPU cubes ran.
pub trait PathGenerator {
    /// The terminal spot of each simulated path.
    fn terminal_spots(
        &self,
        market: &MarketState,
        time_to_expiry: TimeToExpiry,
        config: &SimulationConfig,
    ) -> Vec<f64>;
}

/// The Monte Carlo price of a European option, with its standard error.
///
/// TO IMPLEMENT: simulate terminal spots under the risk-neutral dynamics
/// implied by `market`, apply
/// [`crate::domain::EuropeanOption::payoff`] to each, and reduce the sample to
/// a discounted mean plus the standard error of that mean.
///
/// The two numbers are equally important. A price without its error cannot be
/// compared to the analytic reference in a way that either passes or fails for
/// a principled reason, and the error is also the diagnostic: if it stops
/// falling like one over the square root of the path count, the paths are
/// correlated and the randomness is at fault.
pub fn price_european(
    option: &EuropeanOption,
    market: &MarketState,
    config: &SimulationConfig,
) -> MonteCarloEstimate {
    todo!("simulate {option:?} under {market:?} with {config:?}")
}

/// An invariant violation in a simulation setup or result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MonteCarloError {
    /// A configuration asked for zero paths.
    PathsZero,
    /// A configuration asked for zero time steps.
    StepsZero,
    /// A standard error was infinite or NaN.
    StandardErrorNotFinite {
        /// The rejected value.
        value: f64,
    },
    /// A standard error was negative.
    StandardErrorNegative {
        /// The rejected value.
        value: f64,
    },
}

impl Display for MonteCarloError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::PathsZero => write!(formatter, "a simulation needs at least one path"),
            Self::StepsZero => write!(formatter, "a simulation needs at least one time step"),
            Self::StandardErrorNotFinite { value } => {
                write!(formatter, "standard error must be finite, got {value}")
            }
            Self::StandardErrorNegative { value } => {
                write!(
                    formatter,
                    "standard error must not be negative, got {value}"
                )
            }
        }
    }
}

impl core::error::Error for MonteCarloError {}
