//! The closed-form analytic model for European options.
//!
//! This is the reference every other pricing route is checked against: it is
//! deterministic, it is fast, and it has an exact answer, so a Monte Carlo
//! estimator that disagrees with it beyond its own standard error is wrong,
//! and a GPU kernel that disagrees with it beyond the `f32` budget is wrong.
//!
//! Everything here is `f64` and runs on the CPU.

use crate::domain::{Dollars, EuropeanOption, MarketState};

/// The analytic price of a European option under the model's assumptions.
///
/// TO IMPLEMENT: the closed-form value of `option` given `market`, under
/// lognormal dynamics with constant volatility, a constant risk-free rate, no
/// dividends and no transaction costs.
///
/// Properties worth pinning down in tests before the formula feels finished:
/// the price never falls below the discounted intrinsic value; it is
/// non-decreasing in volatility; a call is non-increasing in the strike and a
/// put non-decreasing; at zero time to expiry the price equals the payoff at
/// the current spot; and call and put prices at the same strike and expiry are
/// linked by a no-arbitrage relation that holds to machine precision.
pub fn price(option: &EuropeanOption, market: &MarketState) -> Dollars {
    todo!("closed-form price of {option:?} under {market:?}")
}

/// The first- and second-order sensitivities of a price to its inputs.
///
/// Fields are plain `f64` rather than newtypes because a sensitivity carries
/// no sign or magnitude invariant that would survive across kinds: a call
/// delta and a put delta have opposite signs, and theta is usually but not
/// always negative.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Greeks {
    /// Sensitivity of the price to the spot.
    pub delta: f64,
    /// Sensitivity of the delta to the spot.
    pub gamma: f64,
    /// Sensitivity of the price to the volatility.
    pub vega: f64,
    /// Sensitivity of the price to the passage of time.
    pub theta: f64,
    /// Sensitivity of the price to the risk-free rate.
    pub rho: f64,
}

/// The analytic sensitivities of a European option price.
///
/// TO IMPLEMENT: the closed-form partial derivatives of [`price`] with respect
/// to spot (first and second order), volatility, time and rate, for the kind
/// of contract in `option` under `market`.
///
/// Each one has a finite-difference check available: bump the corresponding
/// input by a small amount, re-price with [`price`], and compare. That check
/// is the cheapest way to catch a sign error or a missing discount factor, and
/// it is worth writing before the analytic version.
pub fn greeks(option: &EuropeanOption, market: &MarketState) -> Greeks {
    todo!("analytic sensitivities of {option:?} under {market:?}")
}
