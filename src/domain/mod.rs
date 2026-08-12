//! The vocabulary the rest of the crate is written in: validated scalars,
//! contracts, market state, and holdings.
//!
//! Nothing in this module prices anything. It exists so that the pricing code
//! can take its inputs' invariants for granted.

pub mod market;
pub mod option;
pub mod portfolio;

pub use market::{DiscountFactor, MarketState, discount_factor};
pub use option::{
    DomainError, EuropeanOption, ExerciseStyle, OptionKind, Price, RiskFreeRate, Spot, Strike,
    TimeToExpiry, Volatility,
};
pub use portfolio::{Portfolio, Position, Quantity};
