//! The market a contract is priced against, and the discounting it implies.
//!
//! A [`MarketState`] is everything outside the contract that a price depends
//! on. Splitting it from [`crate::domain::option::EuropeanOption`] keeps the
//! two axes of a pricing test independent: hold the contract fixed and vary
//! the market, or hold the market fixed and vary the contract.

use crate::domain::option::{DomainError, RiskFreeRate, Spot, TimeToExpiry, Volatility};

/// The market inputs a price depends on, all pre-validated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarketState {
    spot: Spot,
    volatility: Volatility,
    risk_free_rate: RiskFreeRate,
}

impl MarketState {
    /// Builds a market state from already-validated components.
    #[must_use]
    pub const fn new(spot: Spot, volatility: Volatility, risk_free_rate: RiskFreeRate) -> Self {
        Self {
            spot,
            volatility,
            risk_free_rate,
        }
    }

    /// The current price of the underlying.
    pub const fn spot(&self) -> Spot {
        self.spot
    }

    /// The annualised volatility of the underlying.
    pub const fn volatility(&self) -> Volatility {
        self.volatility
    }

    /// The continuously compounded annual risk-free rate.
    pub const fn risk_free_rate(&self) -> RiskFreeRate {
        self.risk_free_rate
    }
}

/// The factor that converts a cash amount at a future date into its value
/// today: finite and strictly positive.
///
/// It is above one when the rate is negative, which is why the invariant is
/// positivity rather than "at most one".
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct DiscountFactor(f64);

impl DiscountFactor {
    /// Parses a discount factor, rejecting anything not finite or not
    /// positive.
    pub fn new(value: f64) -> Result<Self, DomainError> {
        if !value.is_finite() {
            return Err(DomainError::NotFinite {
                field: "discount factor",
                value,
            });
        }
        if value <= 0.0 {
            return Err(DomainError::DiscountFactorNotPositive { value });
        }
        Ok(Self(value))
    }

    /// The multiplier to apply to a future cash amount.
    pub const fn get(&self) -> f64 {
        self.0
    }
}

/// The discount factor implied by a continuously compounded rate held over a
/// span of time.
///
/// TO IMPLEMENT: the present value today of one unit of currency paid at
/// `time`, under continuous compounding at `rate`. Two properties pin it down
/// and are worth asserting in tests: a zero span discounts by exactly one, and
/// a zero rate discounts by exactly one regardless of the span.
///
/// Note the signature returns a [`DiscountFactor`] rather than a `Result`.
/// Both inputs are already validated, so the only way to leave the factor's
/// domain is an extreme span underflowing the exponential to zero. If that
/// turns out to be reachable with inputs worth supporting, widen the return
/// type to `Result<DiscountFactor, DomainError>` rather than reaching for a
/// panicking constructor.
pub fn discount_factor(rate: RiskFreeRate, time: TimeToExpiry) -> DiscountFactor {
    todo!("present value of one unit paid after {time:?} discounted at {rate:?}")
}
