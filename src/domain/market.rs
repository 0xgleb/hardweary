//! The market a contract is priced against, and the discounting it implies.
//!
//! A [`MarketState`] is everything outside the contract that a price depends
//! on. Splitting it from [`crate::domain::option::EuropeanOption`] keeps the
//! two axes of a pricing test independent: hold the contract fixed and vary
//! the market, or hold the market fixed and vary the contract.
//!
//! The scalars a market state is built from live here too. Each is a newtype
//! with a private field and a smart constructor, so a [`Volatility`] is one
//! that has already been checked and nothing downstream re-checks it. Each also
//! carries a *distinct unit*: a volatility and a rate cannot be added to one
//! another or to a cash amount, and the types say so.

use core::ops::{Add, Mul};

use super::DomainError;
use super::dollars::Dollars;
use super::years::Years;

/// The market inputs a price depends on, all pre-validated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarketState {
    pub spot: Dollars,
    pub volatility: Volatility,
    pub risk_free: Rate,
}

impl MarketState {
    /// Builds a market state, rejecting a spot that is not strictly positive.
    ///
    /// "A spot is positive" is a fact about a *market*, not about the dollar
    /// amount itself, so it is checked here rather than in [`Dollars`]. That is
    /// the split throughout: construction may fail, arithmetic may not.
    pub fn new(
        spot: Dollars,
        volatility: Volatility,
        risk_free: Rate,
    ) -> Result<Self, DomainError> {
        if spot <= Dollars::ZERO {
            return Err(DomainError::SpotNotPositive { value: spot.get() });
        }
        Ok(Self {
            spot,
            volatility,
            risk_free,
        })
    }

    /// The current price of the underlying.
    pub const fn spot(&self) -> Dollars {
        self.spot
    }

    /// The annualised volatility of the underlying.
    pub const fn volatility(&self) -> Volatility {
        self.volatility
    }

    /// The continuously compounded annual risk-free rate.
    pub const fn risk_free(&self) -> Rate {
        self.risk_free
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

    /// The variance rate: volatility squared, per year.
    ///
    /// Returned as a plain number rather than a [`Rate`] even though the
    /// dimension matches, because squaring routinely leaves the sanity band
    /// `Rate` enforces -- a volatility of 5, which the edge-case table
    /// contains, squares to 25.
    #[must_use]
    pub fn squared(self) -> f64 {
        self.0 * self.0
    }

    /// The volatility scaled to a span: `sigma * sqrt(years)`.
    ///
    /// This is the dimensionally meaningful way to combine the two. Volatility
    /// is per square-root-year, so multiplying by the square root of a span in
    /// years cancels the unit and leaves a pure number -- which is why the
    /// result is `f64` and why there is no `Mul<Years> for Volatility`, whose
    /// result would be per-square-root-year times years and mean nothing.
    #[must_use]
    pub fn over(self, span: Years) -> f64 {
        self.0 * span.get().sqrt()
    }
}

/// A continuously compounded annual rate, as a fraction: finite and inside a
/// broad sanity band.
///
/// The band is deliberately wide. Negative policy rates are real, so the lower
/// bound is well below zero rather than at it; the upper bound exists only to
/// catch a percentage that was never converted to a fraction. The bounds are
/// [`Rate::MINIMUM`] and [`Rate::MAXIMUM`] so that no caller and no test has to
/// repeat the numbers.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Rate(f64);

impl Rate {
    /// The most negative rate the domain accepts: -100% per year.
    pub const MINIMUM: f64 = -1.0;
    /// The largest rate the domain accepts: +100% per year.
    pub const MAXIMUM: f64 = 1.0;

    /// Parses a rate, rejecting anything not finite or outside the band from
    /// [`Rate::MINIMUM`] to [`Rate::MAXIMUM`] inclusive.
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

/// Discounting a cash amount, which is the entire purpose of the type: a
/// [`DiscountFactor`] is dimensionless, so applying one to [`Dollars`] leaves
/// dollars.
impl Mul<Dollars> for DiscountFactor {
    type Output = Dollars;

    fn mul(self, rhs: Dollars) -> Dollars {
        rhs * self.0
    }
}

/// The mirror of [`Mul<Dollars> for DiscountFactor`], so a discounted amount
/// reads the same whichever way round it is written.
impl Mul<DiscountFactor> for Dollars {
    type Output = Self;

    fn mul(self, rhs: DiscountFactor) -> Self {
        self * rhs.0
    }
}

/// A rate held for a span of time is a pure number: per-year multiplied by
/// years cancels, which is why the result is `f64` rather than either operand's
/// type.
///
/// This is the exponent every continuous-compounding term is built on, so
/// having it typed means `f64::exp(-(rate * over))` never has to reach through
/// `.get()` on either side.
impl Mul<Years> for Rate {
    type Output = f64;

    fn mul(self, rhs: Years) -> f64 {
        self.0 * rhs.get()
    }
}

/// The mirror of [`Mul<Years> for Rate`].
impl Mul<Rate> for Years {
    type Output = f64;

    fn mul(self, rhs: Rate) -> f64 {
        self.get() * rhs.0
    }
}

/// Adding a bare per-year quantity to a rate, for combining a rate with a
/// variance rate from [`Volatility::squared`].
///
/// The result is left untyped rather than being another [`Rate`] because the
/// sum routinely leaves the band `Rate` validates, and silently re-validating
/// it here would mean a constructor failing in the middle of an expression that
/// has no way to report it. This is the pragmatic seam: a full type-level unit
/// system would carry "per year" through without the band coming into it.
impl Add<f64> for Rate {
    type Output = f64;

    fn add(self, rhs: f64) -> f64 {
        self.0 + rhs
    }
}

/// The mirror of [`Add<f64> for Rate`].
impl Add<Rate> for f64 {
    type Output = Self;

    fn add(self, rhs: Rate) -> Self {
        self + rhs.0
    }
}

/// A bare per-year quantity held over a span of years, which cancels to a pure
/// number exactly as [`Mul<Years> for Rate`] does.
///
/// This exists so a drift term assembled as `rate + variance / 2.0` can be
/// carried over a span without unwrapping anything. It is deliberately loose --
/// `f64` here means "something per year" by convention, not by type.
impl Mul<Years> for f64 {
    type Output = Self;

    fn mul(self, rhs: Years) -> Self {
        self * rhs.get()
    }
}

/// The discount factor implied by a continuously compounded rate held over a
/// span of time.
///
/// TO IMPLEMENT: the present value today of one unit of currency paid `over`
/// from now, under continuous compounding at `rate`. Two properties pin it down
/// and are worth asserting in tests: a zero span discounts by exactly one, and
/// a zero rate discounts by exactly one regardless of the span.
///
/// Note the signature returns a [`DiscountFactor`] rather than a `Result`.
/// Both inputs are already validated, so the only way to leave the factor's
/// domain is an extreme span underflowing the exponential to zero. If that
/// turns out to be reachable with inputs worth supporting, widen the return
/// type to `Result<DiscountFactor, DomainError>` rather than reaching for a
/// panicking constructor.
///
/// This function lives in the same module as [`DiscountFactor`], so the
/// implementation can construct one directly through its private field rather
/// than going through [`DiscountFactor::new`]. That is why no `Result` is
/// needed and why nothing here has to unwrap one.
pub fn discount_factor(rate: Rate, over: Years) -> DiscountFactor {
    todo!("present value of one unit paid after {over:?} discounted at {rate:?}")
}
