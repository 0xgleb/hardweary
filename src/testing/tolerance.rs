//! Ways of asking whether two floating point numbers are close enough.
//!
//! "Close enough" is not one question, and a crate that answers it with a
//! single epsilon ends up with tests that are simultaneously too strict and
//! too loose. The four notions here exist because the tests in this crate ask
//! four genuinely different questions.
//!
//! [`Tolerance::Exact`] is for results that must agree bit for bit. The
//! sequential and rayon-parallel CPU estimators are the case: they compute the
//! same sum from the same seed, so any difference at all means the parallel
//! version reordered the randomness or the reduction, which is the bug that
//! check exists to catch. Anything weaker would let that bug through.
//!
//! [`Tolerance::Absolute`] is for comparisons near zero, where a relative
//! tolerance degenerates. A payoff that should be zero and comes out as
//! 1e-18 differs from the expected value by an infinite fraction but by
//! nothing that matters.
//!
//! [`Tolerance::Relative`] is for large magnitudes, where an absolute
//! tolerance degenerates in the other direction. A price of 1e6 cannot be
//! expected to land within 1e-9 of anything, because `f64` does not have that
//! many digits to spare, let alone the `f32` a GPU returns.
//!
//! [`Tolerance::Statistical`] is for Monte Carlo output, and it is the one
//! that is qualitatively different. The estimate is a random variable: it does
//! not converge to the analytic price, it fluctuates around it with a spread
//! the estimator itself reports. The meaningful question is not "is the error
//! below some epsilon" -- no epsilon is correct, because a large error is
//! merely improbable rather than impossible -- but "is the error within `k`
//! standard errors". Choosing `k` chooses the false-failure rate of the test,
//! which is a decision worth making on purpose.
//!
//! NaN never matches anything, under any notion, including itself. A NaN is
//! always a bug in the code under test, and a comparison that silently
//! accepted it would hide exactly the failure it was written to detect.

use core::cmp::Ordering;

/// How close two numbers have to be to count as equal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tolerance {
    /// Bit-for-bit equality, NaN excluded.
    Exact,
    /// The absolute difference is at most the given bound.
    Absolute(f64),
    /// The absolute difference is at most the given fraction of the expected
    /// magnitude. Note that when the expected value is zero this collapses to
    /// exactness, which is why [`Tolerance::Absolute`] exists.
    Relative(f64),
    /// The absolute difference is at most `sigmas` multiples of the estimate's
    /// own standard error.
    Statistical {
        /// The spread the estimator reported for itself.
        standard_error: f64,
        /// How many multiples of it to allow. Around 4 makes a spurious
        /// failure rare enough for a test suite that runs constantly.
        sigmas: f64,
    },
}

impl Tolerance {
    /// Whether `actual` counts as equal to `expected` under this notion.
    ///
    /// A tolerance that is itself nonsensical -- a negative bound, a negative
    /// standard error, a negative sigma count -- matches nothing, rather than
    /// being quietly reinterpreted as its absolute value.
    #[must_use]
    pub fn matches(&self, actual: f64, expected: f64) -> bool {
        if actual.is_nan() || expected.is_nan() {
            return false;
        }
        let difference = (actual - expected).abs();
        match *self {
            Self::Exact => actual.partial_cmp(&expected).is_some_and(Ordering::is_eq),
            Self::Absolute(bound) => difference <= bound,
            Self::Relative(fraction) => fraction >= 0.0 && difference <= fraction * expected.abs(),
            Self::Statistical {
                standard_error,
                sigmas,
            } => standard_error >= 0.0 && sigmas >= 0.0 && difference <= standard_error * sigmas,
        }
    }

    /// A message describing how far apart the two values are, and how far
    /// apart this notion would have allowed them to be.
    ///
    /// Intended for the message argument of an assertion, so that a failure
    /// reports the budget it blew rather than only the two numbers.
    #[must_use]
    pub fn describe_mismatch(&self, actual: f64, expected: f64) -> String {
        let difference = (actual - expected).abs();
        match *self {
            Self::Exact => {
                format!("expected exactly {expected}, got {actual} (differing by {difference})")
            }
            Self::Absolute(bound) => format!(
                "expected {expected} give or take {bound}, got {actual} (differing by {difference})"
            ),
            Self::Relative(fraction) => format!(
                "expected {expected} within a relative tolerance of {fraction}, got {actual} \
                 (differing by {difference}, allowed {allowed})",
                allowed = fraction * expected.abs()
            ),
            Self::Statistical {
                standard_error,
                sigmas,
            } => format!(
                "expected {expected} within {sigmas} standard errors of {standard_error}, got \
                 {actual} (differing by {difference}, allowed {allowed})",
                allowed = standard_error * sigmas
            ),
        }
    }
}
