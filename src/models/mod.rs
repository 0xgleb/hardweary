//! Pricing models: one analytic, one statistical.
//!
//! The types are re-exported here; the pricing functions are deliberately not,
//! because `black_scholes::price` and `monte_carlo::price_european` answer the
//! same question by different means and a bare `price` at this level would
//! hide which one a call site chose.

pub mod black_scholes;
pub mod monte_carlo;

pub use black_scholes::Greeks;
pub use monte_carlo::{MonteCarloError, MonteCarloEstimate, PathGenerator, SimulationConfig};
