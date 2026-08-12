//! Option contracts and the validated scalars they are built from.
//!
//! Each scalar here is a newtype with a private field and a smart constructor,
//! so a [`Volatility`] is one that has already been checked and nothing
//! downstream re-checks it. The scalars in this module are the ones that carry
//! a *distinct unit*: a volatility, a rate, and a span of time cannot be added
//! to one another or to a cash amount, and the types say so.
//!
//! Cash amounts are deliberately NOT split up here. A spot, a strike and a
//! premium are all quantities of [`Dollars`], and the domain adds and subtracts
//! them constantly -- a payoff is a spot minus a strike. Giving each role its
//! own newtype would forbid that arithmetic and force every calculation down to
//! raw `f64`, which is precisely where errors hide. The role is carried by the
//! field or argument name; the unit is carried by the type.

use core::fmt::{Display, Formatter};

use super::dollars::Dollars;

/// Whether the holder may buy or sell the underlying at the strike.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OptionKind {
    /// The right to buy the underlying at the strike.
    Call,
    /// The right to sell the underlying at the strike.
    Put,
}

/// When the holder is allowed to exercise.
///
/// Only European exercise is modelled for now, which is what makes a
/// closed-form price and a terminal-value-only Monte Carlo estimator
/// applicable. American exercise and path-dependent styles (barrier, Asian,
/// lookback) come later, and they will need an early-exercise boundary and
/// full paths rather than terminal spots, so expect this enum and
/// [`crate::models::monte_carlo::PathGenerator`] to grow together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExerciseStyle {
    /// Exercisable only at expiry.
    European,
}

/// Annualised volatility of the underlying's returns, as a fraction rather
/// than a percentage: finite and non-negative.
///
/// Zero is admitted deliberately. A zero-volatility underlying is degenerate
/// but well defined -- it grows deterministically at the risk-free rate -- and
/// it is a useful limiting case to test both pricing routes against.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Volatility(f64);

impl Volatility {
    /// Parses a volatility, rejecting anything not finite or negative.
    pub fn new(value: f64) -> Result<Self, DomainError> {
        if !value.is_finite() {
            return Err(DomainError::NotFinite {
                field: "volatility",
                value,
            });
        }
        if value < 0.0 {
            return Err(DomainError::VolatilityNegative { value });
        }
        Ok(Self(value))
    }

    /// The annualised volatility, as a fraction (0.2 is twenty percent).
    pub const fn get(&self) -> f64 {
        self.0
    }
}

/// The continuously compounded annual risk-free rate, as a fraction: finite
/// and inside a broad sanity band.
///
/// The band is deliberately wide. Negative policy rates are real, so the lower
/// bound is well below zero rather than at it; the upper bound exists only to
/// catch a percentage that was never converted to a fraction. The bounds are
/// [`RiskFreeRate::MINIMUM`] and [`RiskFreeRate::MAXIMUM`] so that no caller
/// and no test has to repeat the numbers.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct RiskFreeRate(f64);

impl RiskFreeRate {
    /// The most negative rate the domain accepts: -100% per year.
    pub const MINIMUM: f64 = -1.0;
    /// The largest rate the domain accepts: +100% per year.
    pub const MAXIMUM: f64 = 1.0;

    /// Parses a rate, rejecting anything not finite or outside the band from
    /// [`RiskFreeRate::MINIMUM`] to [`RiskFreeRate::MAXIMUM`] inclusive.
    pub fn new(value: f64) -> Result<Self, DomainError> {
        if !value.is_finite() {
            return Err(DomainError::NotFinite {
                field: "risk-free rate",
                value,
            });
        }
        if !(Self::MINIMUM..=Self::MAXIMUM).contains(&value) {
            return Err(DomainError::RateOutOfBand { value });
        }
        Ok(Self(value))
    }

    /// The rate, as a continuously compounded annual fraction.
    pub const fn get(&self) -> f64 {
        self.0
    }
}

/// Time remaining until expiry, in years: finite and non-negative.
///
/// Zero means the contract expires now, which is the case where a price must
/// collapse to the payoff. Keeping it representable makes that identity
/// testable rather than a special case the caller has to avoid.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct TimeToExpiry(f64);

impl TimeToExpiry {
    /// Parses a time to expiry in years, rejecting anything not finite or
    /// negative.
    pub fn new(value: f64) -> Result<Self, DomainError> {
        if !value.is_finite() {
            return Err(DomainError::NotFinite {
                field: "time to expiry",
                value,
            });
        }
        if value < 0.0 {
            return Err(DomainError::TimeToExpiryNegative { value });
        }
        Ok(Self(value))
    }

    /// The time to expiry, in years.
    pub const fn get(&self) -> f64 {
        self.0
    }
}

/// A European option: a kind, a strike, and a time to expiry.
///
/// The spot, the volatility and the rate are deliberately absent -- they
/// belong to the market the contract is priced against, not to the contract
/// itself. See [`crate::domain::market::MarketState`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EuropeanOption {
    kind: OptionKind,
    strike: Dollars,
    time_to_expiry: TimeToExpiry,
}

impl EuropeanOption {
    /// Builds a contract, rejecting a strike that is not strictly positive.
    ///
    /// "A strike is positive" is a fact about a *contract*, not about the
    /// dollar amount itself, so it is checked here rather than in [`Dollars`].
    /// That is the split throughout: construction may fail, arithmetic may not.
    pub fn new(
        kind: OptionKind,
        strike: Dollars,
        time_to_expiry: TimeToExpiry,
    ) -> Result<Self, DomainError> {
        if strike <= Dollars::ZERO {
            return Err(DomainError::StrikeNotPositive {
                value: strike.get(),
            });
        }
        Ok(Self {
            kind,
            strike,
            time_to_expiry,
        })
    }

    /// Whether this is a call or a put.
    pub const fn kind(&self) -> OptionKind {
        self.kind
    }

    /// The exercise price.
    pub const fn strike(&self) -> Dollars {
        self.strike
    }

    /// The remaining life of the contract, in years.
    pub const fn time_to_expiry(&self) -> TimeToExpiry {
        self.time_to_expiry
    }

    /// When the contract may be exercised. Always European, for now.
    pub const fn exercise_style(&self) -> ExerciseStyle {
        ExerciseStyle::European
    }

    /// The intrinsic value of the contract at expiry, given the spot the
    /// underlying actually settled at.
    ///
    /// TO IMPLEMENT: the terminal value of this contract's kind against
    /// `terminal_spot` and this contract's strike. It is the function every
    /// Monte Carlo path is ultimately averaged over, and it is what a price
    /// must converge to as the time to expiry goes to zero, so both the
    /// analytic model and the simulation depend on getting it right.
    /// Both arms are now expressible with the operators on [`Dollars`]:
    /// subtract, then clamp at [`Dollars::ZERO`]. Nothing here needs a
    /// `Result`, and nothing needs to reach for the raw `f64`.
    pub fn payoff(&self, terminal_spot: Dollars) -> Dollars {
        match self.kind() {
            OptionKind::Call => todo!("call payoff: {terminal_spot:?} against {:?}", self.strike),
            OptionKind::Put => todo!("put payoff: {terminal_spot:?} against {:?}", self.strike),
        }
    }
}

/// An invariant violation caught while parsing a domain scalar.
///
/// Each variant names the specific rule that was broken and carries the value
/// that broke it, so a failure is diagnosable without re-running the caller.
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
    /// A time to expiry was negative.
    TimeToExpiryNegative {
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
                minimum = RiskFreeRate::MINIMUM,
                maximum = RiskFreeRate::MAXIMUM
            ),
            Self::TimeToExpiryNegative { value } => {
                write!(
                    formatter,
                    "time to expiry must not be negative, got {value}"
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
