//! Option contracts and the validated scalars they are built from.
//!
//! Every scalar in this module is a newtype with a private field and a smart
//! constructor. A value of type [`Spot`] is a spot price that has already been
//! checked to be finite and strictly positive; nothing downstream re-checks it,
//! and nothing downstream can construct an invalid one. That is the whole
//! point of the newtypes: the pricing code takes the invariants as given.

use core::fmt::{Display, Formatter};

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

/// The current price of the underlying: finite and strictly positive.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Spot(f64);

impl Spot {
    /// Parses a spot price, rejecting anything not finite or not positive.
    pub fn new(value: f64) -> Result<Self, DomainError> {
        if !value.is_finite() {
            return Err(DomainError::NotFinite {
                field: "spot",
                value,
            });
        }
        if value <= 0.0 {
            return Err(DomainError::SpotNotPositive { value });
        }
        Ok(Self(value))
    }

    /// The underlying price, in the currency the contract settles in.
    pub const fn get(&self) -> f64 {
        self.0
    }
}

/// The exercise price of a contract: finite and strictly positive.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Strike(f64);

impl Strike {
    /// Parses a strike, rejecting anything not finite or not positive.
    pub fn new(value: f64) -> Result<Self, DomainError> {
        if !value.is_finite() {
            return Err(DomainError::NotFinite {
                field: "strike",
                value,
            });
        }
        if value <= 0.0 {
            return Err(DomainError::StrikeNotPositive { value });
        }
        Ok(Self(value))
    }

    /// The exercise price, in the currency the contract settles in.
    pub const fn get(&self) -> f64 {
        self.0
    }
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

/// A contract value: finite and non-negative.
///
/// Every quantity this crate prices is an option premium or a payoff, and
/// neither can be negative -- the holder of an option is never obliged to
/// exercise. A pricing routine that wants to return a negative number has a
/// bug, and the type says so.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Price(f64);

impl Price {
    /// Parses a price, rejecting anything not finite or negative.
    pub fn new(value: f64) -> Result<Self, DomainError> {
        if !value.is_finite() {
            return Err(DomainError::NotFinite {
                field: "price",
                value,
            });
        }
        if value < 0.0 {
            return Err(DomainError::PriceNegative { value });
        }
        Ok(Self(value))
    }

    /// The price, in the currency the contract settles in.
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
    strike: Strike,
    time_to_expiry: TimeToExpiry,
}

impl EuropeanOption {
    /// Builds a contract from already-validated components.
    #[must_use]
    pub const fn new(kind: OptionKind, strike: Strike, time_to_expiry: TimeToExpiry) -> Self {
        Self {
            kind,
            strike,
            time_to_expiry,
        }
    }

    /// Whether this is a call or a put.
    pub const fn kind(&self) -> OptionKind {
        self.kind
    }

    /// The exercise price.
    pub const fn strike(&self) -> Strike {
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
    pub fn payoff(&self, terminal_spot: Spot) -> Price {
        todo!("intrinsic value of {self:?} settling at {terminal_spot:?}")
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
    /// A price was negative.
    PriceNegative {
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
            Self::PriceNegative { value } => {
                write!(formatter, "price must not be negative, got {value}")
            }
            Self::DiscountFactorNotPositive { value } => write!(
                formatter,
                "discount factor must be strictly positive, got {value}"
            ),
        }
    }
}

impl core::error::Error for DomainError {}
