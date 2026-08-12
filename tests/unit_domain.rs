//! Unit tests for the validated domain scalars.
//!
//! Everything exercised here is already implemented, so every test in this file
//! must pass today and none of them is `#[ignore]`d. A failure means a smart
//! constructor stopped enforcing its invariant, which is the one class of bug
//! the rest of the crate is entitled to assume away.
//!
//! Assertions match on the specific `DomainError` variant rather than on a
//! rendered message. The message is presentation and may be reworded; the
//! variant is the contract. A test that asserts on a string turns a harmless
//! copy edit into a failing build and teaches nobody anything.

use hardweary::domain::{
    DiscountFactor, DomainError, EuropeanOption, ExerciseStyle, MarketState, OptionKind, Portfolio,
    Position, Price, Quantity, RiskFreeRate, Spot, Strike, TimeToExpiry, Volatility,
};

#[test]
fn rejects_non_finite_spot() {
    assert!(matches!(
        Spot::new(f64::NAN),
        Err(DomainError::NotFinite { field: "spot", .. })
    ));
    assert!(matches!(
        Spot::new(f64::INFINITY),
        Err(DomainError::NotFinite { field: "spot", .. })
    ));
    assert!(matches!(
        Spot::new(f64::NEG_INFINITY),
        Err(DomainError::NotFinite { field: "spot", .. })
    ));
}

#[test]
fn rejects_zero_spot() {
    assert!(matches!(
        Spot::new(0.0),
        Err(DomainError::SpotNotPositive { .. })
    ));
}

#[test]
fn rejects_negative_spot() {
    assert!(matches!(
        Spot::new(-1.0),
        Err(DomainError::SpotNotPositive { .. })
    ));
}

#[test]
fn accepts_the_smallest_positive_spot() {
    let spot = Spot::new(f64::MIN_POSITIVE).expect("the smallest positive f64 is a legal spot");
    assert!(spot.get() > 0.0);
}

#[test]
fn rejects_non_finite_strike() {
    assert!(matches!(
        Strike::new(f64::NAN),
        Err(DomainError::NotFinite {
            field: "strike",
            ..
        })
    ));
}

#[test]
fn rejects_zero_strike() {
    assert!(matches!(
        Strike::new(0.0),
        Err(DomainError::StrikeNotPositive { .. })
    ));
}

#[test]
fn rejects_negative_strike() {
    assert!(matches!(
        Strike::new(-0.5),
        Err(DomainError::StrikeNotPositive { .. })
    ));
}

#[test]
fn rejects_negative_volatility() {
    assert!(matches!(
        Volatility::new(-0.001),
        Err(DomainError::VolatilityNegative { .. })
    ));
}

#[test]
fn rejects_non_finite_volatility() {
    assert!(matches!(
        Volatility::new(f64::INFINITY),
        Err(DomainError::NotFinite {
            field: "volatility",
            ..
        })
    ));
}

/// Zero volatility is a legal, degenerate market: the underlying grows
/// deterministically at the risk-free rate. Keeping it representable is what
/// makes the limiting case testable instead of a case the caller must avoid.
#[test]
fn accepts_zero_volatility() {
    assert!(Volatility::new(0.0).is_ok());
}

#[test]
fn rejects_rate_below_the_band() {
    assert!(matches!(
        RiskFreeRate::new(RiskFreeRate::MINIMUM - 0.001),
        Err(DomainError::RateOutOfBand { .. })
    ));
}

#[test]
fn rejects_rate_above_the_band() {
    assert!(matches!(
        RiskFreeRate::new(RiskFreeRate::MAXIMUM + 0.001),
        Err(DomainError::RateOutOfBand { .. })
    ));
}

#[test]
fn rejects_non_finite_rate() {
    assert!(matches!(
        RiskFreeRate::new(f64::NAN),
        Err(DomainError::NotFinite {
            field: "risk-free rate",
            ..
        })
    ));
}

/// The band is inclusive at both ends. Testing the boundary rather than a value
/// near it is the point: an accidental `<` for `<=` is invisible everywhere
/// else.
#[test]
fn accepts_the_rate_band_boundaries() {
    assert!(RiskFreeRate::new(RiskFreeRate::MINIMUM).is_ok());
    assert!(RiskFreeRate::new(RiskFreeRate::MAXIMUM).is_ok());
}

/// Negative policy rates are real, so the lower bound sits well below zero
/// rather than at it.
#[test]
fn accepts_a_negative_rate_inside_the_band() {
    assert!(RiskFreeRate::new(-0.05).is_ok());
}

#[test]
fn rejects_negative_time_to_expiry() {
    assert!(matches!(
        TimeToExpiry::new(-0.0001),
        Err(DomainError::TimeToExpiryNegative { .. })
    ));
}

#[test]
fn rejects_non_finite_time_to_expiry() {
    assert!(matches!(
        TimeToExpiry::new(f64::INFINITY),
        Err(DomainError::NotFinite {
            field: "time to expiry",
            ..
        })
    ));
}

/// A contract expiring now is the case where a price must collapse to the
/// payoff, so zero has to be representable for that identity to be assertable.
#[test]
fn accepts_zero_time_to_expiry() {
    assert!(TimeToExpiry::new(0.0).is_ok());
}

#[test]
fn rejects_negative_price() {
    assert!(matches!(
        Price::new(-0.01),
        Err(DomainError::PriceNegative { .. })
    ));
}

#[test]
fn rejects_non_finite_price() {
    assert!(matches!(
        Price::new(f64::NAN),
        Err(DomainError::NotFinite { field: "price", .. })
    ));
}

/// A worthless option is worth zero, not an error.
#[test]
fn accepts_zero_price() {
    assert!(Price::new(0.0).is_ok());
}

#[test]
fn rejects_zero_discount_factor() {
    assert!(matches!(
        DiscountFactor::new(0.0),
        Err(DomainError::DiscountFactorNotPositive { .. })
    ));
}

#[test]
fn rejects_negative_discount_factor() {
    assert!(matches!(
        DiscountFactor::new(-1.0),
        Err(DomainError::DiscountFactorNotPositive { .. })
    ));
}

/// The invariant is positivity, not "at most one": a negative rate discounts to
/// a factor above one, and rejecting that would reject a real market.
#[test]
fn accepts_discount_factor_above_one() {
    let factor = DiscountFactor::new(1.05).expect("a negative rate implies a factor above one");
    assert!(factor.get() > 1.0);
}

#[test]
fn rejects_non_finite_quantity() {
    assert!(matches!(
        Quantity::new(f64::NAN),
        Err(DomainError::NotFinite {
            field: "quantity",
            ..
        })
    ));
}

/// A negative quantity is a short position and a zero quantity is a closed-out
/// leg. Both are states a scenario run has to keep handling rather than reject.
#[test]
fn accepts_negative_and_zero_quantities() {
    assert!(Quantity::new(-10.0).is_ok());
    assert!(Quantity::new(0.0).is_ok());
}

/// The only exercise style modelled today. This test exists so that adding
/// American exercise cannot silently leave the accessor reporting European.
#[test]
fn european_option_reports_european_exercise_style() {
    let option = build_option(OptionKind::Call, 100.0, 1.0).expect("the test contract is legal");
    assert_eq!(option.exercise_style(), ExerciseStyle::European);
}

/// Positions in the same contract are deliberately not netted -- netting is a
/// policy decision belonging to whatever consumes the portfolio.
#[test]
fn portfolio_keeps_every_position_in_insertion_order_without_netting() {
    let option = build_option(OptionKind::Call, 100.0, 1.0).expect("the test contract is legal");
    let long = Position::new(
        option,
        Quantity::new(5.0).expect("a finite quantity is legal"),
    );
    let short = Position::new(
        option,
        Quantity::new(-5.0).expect("a finite quantity is legal"),
    );

    let mut portfolio = Portfolio::new();
    portfolio.push(long);
    portfolio.push(short);

    assert_eq!(portfolio.positions().len(), 2);
    assert_eq!(portfolio.positions().first(), Some(&long));
    assert_eq!(portfolio.positions().get(1), Some(&short));
}

/// A market at the legal extremes of two of its three axes still constructs,
/// which is what lets the limiting-case tests elsewhere in the suite exist.
#[test]
fn accepts_a_market_at_the_legal_boundaries() {
    let market = MarketState::new(
        Spot::new(1.0).expect("a positive spot is legal"),
        Volatility::new(0.0).expect("zero volatility is legal"),
        RiskFreeRate::new(RiskFreeRate::MINIMUM).expect("the band boundary is legal"),
    );
    assert!(Volatility::new(market.volatility().get()).is_ok());
    assert!(RiskFreeRate::new(market.risk_free_rate().get()).is_ok());
}

/// Builds a contract from raw numbers.
///
/// Fallible rather than panicking because the crate forbids `expect` outside a
/// test function, and this helper is not one -- the callers are.
fn build_option(
    kind: OptionKind,
    strike: f64,
    time_to_expiry: f64,
) -> Result<EuropeanOption, DomainError> {
    Ok(EuropeanOption::new(
        kind,
        Strike::new(strike)?,
        TimeToExpiry::new(time_to_expiry)?,
    ))
}
