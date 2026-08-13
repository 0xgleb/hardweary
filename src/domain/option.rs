//! Option contracts: the terms of the deal, and nothing about the market it is
//! priced against.
//!
//! A contract is built through a smart constructor, so an [`EuropeanOption`]
//! is one whose strike has already been checked and nothing downstream
//! re-checks it.
//!
//! A strike is a quantity of [`Dollars`] rather than a newtype of its own, and
//! so is the payoff it produces. The domain adds and subtracts those amounts
//! constantly -- a payoff is a spot minus a strike -- so they share one unit
//! type; see [`crate::domain::dollars`] for why. The role is carried by the
//! field or argument name; the unit is carried by the type.

use super::DomainError;
use super::dollars::Dollars;
use super::years::Years;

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

/// A European option: a kind, a strike, and a time to expiry.
///
/// The spot, the volatility and the rate are deliberately absent -- they
/// belong to the market the contract is priced against, not to the contract
/// itself. See [`crate::domain::market::MarketState`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EuropeanOption {
    pub kind: OptionKind,
    pub strike: Dollars,
    pub until_expiry: Years,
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
        until_expiry: Years,
    ) -> Result<Self, DomainError> {
        if strike <= Dollars::ZERO {
            return Err(DomainError::StrikeNotPositive {
                value: strike.get(),
            });
        }
        Ok(Self {
            kind,
            strike,
            until_expiry,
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
    pub const fn until_expiry(&self) -> Years {
        self.until_expiry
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
        (match self.kind() {
            OptionKind::Call => terminal_spot - self.strike(),
            OptionKind::Put => self.strike() - terminal_spot,
        })
        .max(Dollars::ZERO)
    }
}
