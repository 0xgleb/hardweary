//! A holding of option positions.
//!
//! This is a placeholder for later scenario and risk work (value at risk,
//! conditional value at risk, stressed revaluation), so it carries structure
//! and no valuation logic at all. Valuing a portfolio means choosing a pricing
//! model, and that choice belongs to the caller rather than to the container.

use super::DomainError;
use super::option::EuropeanOption;

/// A signed number of contracts: finite.
///
/// Negative means short. Zero is admitted and represents a leg that has been
/// closed out but not removed, which is exactly the state a scenario run has
/// to keep handling rather than reject.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Quantity(f64);

impl Quantity {
    /// Parses a quantity, rejecting anything not finite.
    pub fn new(value: f64) -> Result<Self, DomainError> {
        if !value.is_finite() {
            return Err(DomainError::NotFinite {
                field: "quantity",
                value,
            });
        }
        Ok(Self(value))
    }

    /// The signed number of contracts held.
    pub const fn get(&self) -> f64 {
        self.0
    }
}

/// A quantity of one contract.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Position {
    option: EuropeanOption,
    quantity: Quantity,
}

impl Position {
    /// Builds a position from an already-validated contract and quantity.
    #[must_use]
    pub const fn new(option: EuropeanOption, quantity: Quantity) -> Self {
        Self { option, quantity }
    }

    /// The contract held.
    pub const fn option(&self) -> EuropeanOption {
        self.option
    }

    /// How many of it are held, signed.
    pub const fn quantity(&self) -> Quantity {
        self.quantity
    }
}

/// A collection of positions.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Portfolio {
    positions: Vec<Position>,
}

impl Portfolio {
    /// An empty portfolio.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The positions held, in insertion order.
    pub fn positions(&self) -> &[Position] {
        &self.positions
    }

    /// Adds a position to the portfolio.
    ///
    /// Positions in the same contract are not netted. Netting is a policy
    /// decision that belongs to whatever consumes the portfolio, so the
    /// container keeps what it was given.
    pub fn push(&mut self, position: Position) {
        self.positions.push(position);
    }
}
