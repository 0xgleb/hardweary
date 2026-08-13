//! The unit every cash amount in this crate is denominated in.
//!
//! Spot prices, strikes, premiums and payoffs are all quantities of the same
//! thing, and the domain constantly combines them: a payoff is a spot minus a
//! strike, and put-call parity adds a premium to a discounted strike. Modelling
//! them as three unrelated newtypes would forbid exactly the arithmetic the
//! subject is made of, and would push every calculation down to raw `f64` --
//! which is where mistakes actually happen. So there is one unit type, and it
//! knows how to do arithmetic.
//!
//! The operators it has are the ones that make dimensional sense. Adding or
//! subtracting two amounts gives an amount. Scaling by a dimensionless factor
//! gives an amount. Dividing two amounts cancels the unit and gives a plain
//! number.
//!
//! Multiplying two amounts is deliberately absent, and should stay absent:
//! dollars times dollars is dollars squared, which is not a thing this domain
//! has any use for, and an `impl Mul<Dollars> for Dollars` returning `Dollars`
//! would be a lie that silently swallows a whole class of formula errors. If a
//! calculation seems to want it, one of the two operands is really a ratio and
//! should be an `f64`.
//!
//! A full type-level unit system would enforce this rather than relying on
//! which impls happen to exist, but that is a much larger machine than a
//! single-currency option pricer needs.

use core::iter::Sum;
use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use super::DomainError;

/// A quantity of dollars.
///
/// The only invariant is that the amount is finite. Negative amounts are
/// legal and meaningful: `spot - strike` is a real dollar amount whether or
/// not it happens to be positive, and a type that forbade it would make the
/// intermediate steps of a payoff unrepresentable.
///
/// Notably, "a premium is never negative" is NOT enforced here. That is a
/// claim about a particular result of a particular calculation, and it belongs
/// in a test that checks the calculation -- not in a constructor that would
/// also reject the honest intermediate values on the way there.
///
/// Arithmetic is deliberately infallible. Adding two finite amounts can in
/// principle overflow to infinity near the extremes of `f64`, and these
/// operators will not catch that; the numerical tests are what pin down that
/// real inputs stay in range. The alternative -- a `Result` on every addition
/// -- would make the pricing code unreadable for a failure mode that does not
/// occur at any plausible spot price.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default)]
pub struct Dollars(f64);

impl Dollars {
    /// No dollars at all. The additive identity, and the floor a payoff is
    /// clamped to.
    pub const ZERO: Self = Self(0.0);

    /// Parses a dollar amount, rejecting only non-finite values.
    pub fn new(value: f64) -> Result<Self, DomainError> {
        if value.is_finite() {
            Ok(Self(value))
        } else {
            Err(DomainError::NotFinite {
                field: "dollars",
                value,
            })
        }
    }

    /// The amount, as a plain number of dollars.
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }

    /// The larger of two amounts.
    ///
    /// Spelled out rather than derived from `Ord`, because `f64` has no total
    /// order and this type is `PartialOrd` only.
    #[must_use]
    pub fn max(self, other: Self) -> Self {
        Self(self.0.max(other.0))
    }

    /// The smaller of two amounts.
    #[must_use]
    pub fn min(self, other: Self) -> Self {
        Self(self.0.min(other.0))
    }
}

impl Add for Dollars {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}

impl Sub for Dollars {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }
}

impl Neg for Dollars {
    type Output = Self;

    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl AddAssign for Dollars {
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}

impl SubAssign for Dollars {
    fn sub_assign(&mut self, rhs: Self) {
        self.0 -= rhs.0;
    }
}

/// Scaling by a dimensionless factor -- a probability, a weight, a quantity.
impl Mul<f64> for Dollars {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self {
        Self(self.0 * rhs)
    }
}

/// The mirror of [`Mul<f64> for Dollars`], so `0.5 * amount` reads as it would
/// on paper.
impl Mul<Dollars> for f64 {
    type Output = Dollars;

    fn mul(self, rhs: Dollars) -> Dollars {
        Dollars(self * rhs.0)
    }
}

/// Dividing by a dimensionless factor -- notably averaging a sum of payoffs
/// over the number of Monte Carlo paths.
impl Div<f64> for Dollars {
    type Output = Self;

    fn div(self, rhs: f64) -> Self {
        Self(self.0 / rhs)
    }
}

/// Dividing one cash amount by another cancels the unit, so the result is a
/// plain number: a spot over a strike is moneyness, and moneyness is a ratio,
/// not an amount of money. This is the operation `ln(spot / strike)` needs.
///
/// Dividing by [`Dollars::ZERO`] yields an infinity, exactly as it would for
/// the underlying `f64`. A strike cannot be zero -- `EuropeanOption::new`
/// rejects it -- so the case does not arise on the path that matters.
impl Div for Dollars {
    type Output = f64;

    fn div(self, rhs: Self) -> f64 {
        self.0 / rhs.0
    }
}

impl Sum for Dollars {
    fn sum<SummandSource: Iterator<Item = Self>>(iterator: SummandSource) -> Self {
        iterator.fold(Self::ZERO, Add::add)
    }
}

impl<'summand> Sum<&'summand Self> for Dollars {
    fn sum<SummandSource: Iterator<Item = &'summand Self>>(iterator: SummandSource) -> Self {
        iterator.copied().sum()
    }
}
