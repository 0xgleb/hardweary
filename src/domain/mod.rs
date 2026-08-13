//! The vocabulary the rest of the crate is written in: validated scalars,
//! contracts, market state, and holdings.
//!
//! Nothing in this module prices anything. It exists so that the pricing code
//! can take its inputs' invariants for granted.

use core::fmt::{Display, Formatter};

pub mod dollars;
pub mod market;
pub mod option;
pub mod portfolio;
pub mod years;

pub use dollars::Dollars;
pub use market::{DiscountFactor, MarketState, Rate, Volatility, discount_factor};
pub use option::{EuropeanOption, ExerciseStyle, OptionKind};
pub use portfolio::{Portfolio, Position, Quantity};
pub use years::Years;

/// An invariant violation caught while parsing a domain scalar.
///
/// Each variant names the specific rule that was broken and carries the value
/// that broke it, so a failure is diagnosable without re-running the caller.
///
/// It is declared here rather than in any one submodule because every module in
/// the domain -- cash amounts, spans of time, market state, contracts and
/// holdings -- parses its own inputs and returns this same error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DomainError {
    /// The value was infinite or NaN.
    NotFinite {
        /// The domain concept being parsed, for the message.
        field: &'static str,
        /// The rejected value.
        value: f64,
    },
    /// A spot price was zero or negative.
    SpotNotPositive {
        /// The rejected value.
        value: f64,
    },
    /// A strike was zero or negative.
    StrikeNotPositive {
        /// The rejected value.
        value: f64,
    },
    /// A volatility was negative.
    VolatilityNegative {
        /// The rejected value.
        value: f64,
    },
    /// A risk-free rate fell outside the accepted band.
    RateOutOfBand {
        /// The rejected value.
        value: f64,
    },
    /// A span of years was negative.
    YearsNegative {
        /// The rejected value.
        value: f64,
    },
    /// A discount factor was zero or negative.
    DiscountFactorNotPositive {
        /// The rejected value.
        value: f64,
    },
}

impl Display for DomainError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::NotFinite { field, value } => {
                write!(formatter, "{field} must be finite, got {value}")
            }
            Self::SpotNotPositive { value } => {
                write!(formatter, "spot must be strictly positive, got {value}")
            }
            Self::StrikeNotPositive { value } => {
                write!(formatter, "strike must be strictly positive, got {value}")
            }
            Self::VolatilityNegative { value } => {
                write!(formatter, "volatility must not be negative, got {value}")
            }
            Self::RateOutOfBand { value } => write!(
                formatter,
                "risk-free rate must lie between {minimum} and {maximum}, got {value}",
                minimum = Rate::MINIMUM,
                maximum = Rate::MAXIMUM
            ),
            Self::YearsNegative { value } => {
                write!(
                    formatter,
                    "a span of years must not be negative, got {value}"
                )
            }
            Self::DiscountFactorNotPositive { value } => write!(
                formatter,
                "discount factor must be strictly positive, got {value}"
            ),
        }
    }
}

impl core::error::Error for DomainError {}
