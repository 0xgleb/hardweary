//! The closed-form analytic model for European options.
//!
//! This is the reference every other pricing route is checked against: it is
//! deterministic, it is fast, and it has an exact answer, so a Monte Carlo
//! estimator that disagrees with it beyond its own standard error is wrong,
//! and a GPU kernel that disagrees with it beyond the `f32` budget is wrong.
//!
//! Everything here is `f64` and runs on the CPU.

use crate::domain::{Dollars, EuropeanOption, MarketState, OptionKind, Rate, Volatility, Years};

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
    // Read through the accessors rather than destructuring: the fields of
    // `EuropeanOption` and `MarketState` are private to their own modules, so
    // a pattern like `let EuropeanOption { strike, .. } = option;` cannot see
    // them from here. Every one of these is `Copy`, so this is a plain read.
    let strike = option.strike();
    let until_expiry = option.until_expiry();
    let spot = market.spot();
    let volatility = market.volatility();
    let risk_free = market.risk_free();

    if until_expiry == Years::ZERO {
        return option.payoff(spot);
    }

    match option.kind() {
        OptionKind::Call => call(strike, spot, volatility, risk_free, until_expiry),
        OptionKind::Put => put(strike, spot, volatility, risk_free, until_expiry),
    }
}

fn call(
    strike: Dollars,
    spot: Dollars,
    vol: Volatility,
    risk_free: Rate,
    until_expiry: Years,
) -> Dollars {
    let d1 = ((spot / strike).ln() + (risk_free + vol.squared() / 2.0) * until_expiry)
        / vol.over(until_expiry);

    let d2 = d1 - vol.over(until_expiry);

    spot * normal_cdf(d1) - strike * f64::exp(-(risk_free * until_expiry)) * normal_cdf(d2)
}

fn put(
    strike: Dollars,
    spot: Dollars,
    vol: Volatility,
    risk_free: Rate,
    until_expiry: Years,
) -> Dollars {
    let d1 = ((spot / strike).ln() + (risk_free + vol.squared() / 2.0) * until_expiry)
        / vol.over(until_expiry);

    let d2 = d1 - vol.over(until_expiry);

    normal_cdf(-d2) * strike * f64::exp(-(risk_free * until_expiry)) - normal_cdf(-d1) * spot
}

/// Normal CDF (Cumulative Distribution Function)
fn normal_cdf(x: f64) -> f64 {
    f64::midpoint(1.0, libm::erf(x / f64::sqrt(2.0)))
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
