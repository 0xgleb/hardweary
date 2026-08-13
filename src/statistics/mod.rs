//! Sample statistics, kept separate from any model that produces samples.
//!
//! These functions are what the statistical tests are written against. A
//! random number generator is judged by feeding it a large batch and checking
//! that the batch has mean near zero and variance near one; a Monte Carlo
//! estimator is judged by checking that its standard error falls as one over
//! the square root of the sample count. Both checks need the same two
//! quantities, so they live here rather than inside either subject.

use core::fmt::{Display, Formatter};

/// The first two central moments of a sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moments {
    mean: f64,
    variance: f64,
}

impl Moments {
    /// Parses a pair of moments, rejecting non-finite values and a negative
    /// variance.
    pub fn new(mean: f64, variance: f64) -> Result<Self, StatisticsError> {
        if !mean.is_finite() {
            return Err(StatisticsError::NotFinite {
                field: "mean",
                value: mean,
            });
        }
        if !variance.is_finite() {
            return Err(StatisticsError::NotFinite {
                field: "variance",
                value: variance,
            });
        }
        if variance < 0.0 {
            return Err(StatisticsError::VarianceNegative { value: variance });
        }
        Ok(Self { mean, variance })
    }

    /// The sample mean.
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    /// The sample variance.
    pub const fn variance(&self) -> f64 {
        self.variance
    }

    /// The sample standard deviation, in the same units as the samples.
    pub fn standard_deviation(&self) -> f64 {
        self.variance.sqrt()
    }
}

/// The mean and variance of `samples`, or `None` if there are none.
///
/// TO IMPLEMENT: a single pass that produces both moments. Returning `None`
/// for an empty slice is the contract -- an empty sample has no mean, and the
/// caller has to decide what that means rather than receive a fabricated zero.
///
/// Two things are worth deciding explicitly rather than by accident: whether
/// the variance is the population or the sample (Bessel-corrected) one, since
/// the standard error of a Monte Carlo estimate is conventionally built from
/// the latter; and how the accumulation resists cancellation, since a naive
/// sum of squares loses most of its precision when the mean is large relative
/// to the spread. A one-sample-at-a-time updating scheme avoids both problems
/// and is what makes this function trustworthy on a million paths.
pub fn moments(samples: &[f64]) -> Option<Moments> {
    #[expect(clippy::cast_precision_loss)]
    let n = samples.len() as f64;

    if n <= 1. {
        return None;
    }

    let mean: f64 = samples.iter().copied().sum::<f64>() / n;
    let variance = samples
        .iter()
        .map(|sample| *sample - mean)
        .map(|diff| diff.powi(2))
        .sum::<f64>()
        / n;

    Some(Moments { mean, variance })
}

/// The standard error of a mean estimated from `sample_count` samples with the
/// given sample standard deviation.
///
/// TO IMPLEMENT: the spread of the estimator itself, as opposed to the spread
/// of the underlying samples.
///
/// This is the function that gives a Monte Carlo price its error bar, and its
/// scaling in `sample_count` is precisely what the statistical tests assert:
/// hold the standard deviation fixed, quadruple the count, and the result must
/// halve.
pub fn standard_error(sample_standard_deviation: f64, sample_count: usize) -> f64 {
    todo!("standard error over {sample_count} samples with spread {sample_standard_deviation}")
}

/// An invariant violation in a statistical quantity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StatisticsError {
    /// The value was infinite or NaN.
    NotFinite {
        /// The quantity being parsed, for the message.
        field: &'static str,
        /// The rejected value.
        value: f64,
    },
    /// A variance was negative.
    VarianceNegative {
        /// The rejected value.
        value: f64,
    },
}

impl Display for StatisticsError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::NotFinite { field, value } => {
                write!(formatter, "{field} must be finite, got {value}")
            }
            Self::VarianceNegative { value } => {
                write!(formatter, "variance must not be negative, got {value}")
            }
        }
    }
}

impl core::error::Error for StatisticsError {}
