//! Unit tests for the validated domain scalars and for dollar arithmetic.
//!
//! Everything exercised here is already implemented, so every test in this file
//! must pass today and none of them is `#[ignore]`d. A failure means a smart
//! constructor stopped enforcing its invariant, or an operator stopped meaning
//! what the pricing code assumes it means -- which is the one class of bug the
//! rest of the crate is entitled to assume away.
//!
//! Assertions match on the specific `DomainError` variant rather than on a
//! rendered message. The message is presentation and may be reworded; the
//! variant is the contract. A test that asserts on a string turns a harmless
//! copy edit into a failing build and teaches nobody anything.
//!
//! The arithmetic assertions compare `Dollars` against `Dollars` rather than
//! unwrapping to `f64`. Every literal used is exactly representable in binary
//! floating point, so the comparisons are exact by construction rather than by
//! luck, and comparing the domain type keeps the test honest about which
//! operator it is exercising.

use hardweary::domain::{
    DiscountFactor, Dollars, DomainError, EuropeanOption, ExerciseStyle, MarketState, OptionKind,
    Portfolio, Position, Quantity, RiskFreeRate, TimeToExpiry, Volatility,
};

#[test]
fn dollars_reject_non_finite_amounts() {
    assert!(matches!(
        Dollars::new(f64::NAN),
        Err(DomainError::NotFinite {
            field: "dollars",
            ..
        })
    ));
    assert!(matches!(
        Dollars::new(f64::INFINITY),
        Err(DomainError::NotFinite {
            field: "dollars",
            ..
        })
    ));
    assert!(matches!(
        Dollars::new(f64::NEG_INFINITY),
        Err(DomainError::NotFinite {
            field: "dollars",
            ..
        })
    ));
}

/// Finiteness is the only invariant. A negative amount is a real quantity of
/// dollars, and a type that rejected one would make the intermediate steps of
/// an ordinary calculation unrepresentable.
#[test]
fn dollars_accept_negative_amounts() {
    let owed = Dollars::new(-42.5).expect("a finite negative amount is legal");
    assert!(owed < Dollars::ZERO, "{owed:?} should be below zero");
}

#[test]
fn dollars_add_and_subtract_amounts() {
    let larger = Dollars::new(101.5).expect("a finite amount is legal");
    let smaller = Dollars::new(100.0).expect("a finite amount is legal");
    let gap = Dollars::new(1.5).expect("a finite amount is legal");

    assert_eq!(larger - smaller, gap);
    assert_eq!(smaller + gap, larger);
}

/// Subtraction may cross zero, and when it does the result is an ordinary
/// negative amount rather than an error. This is the case that made a
/// `Result`-returning constructor unworkable as the only way to build a cash
/// value.
#[test]
fn dollars_subtraction_may_cross_zero() {
    let smaller = Dollars::new(90.0).expect("a finite amount is legal");
    let larger = Dollars::new(100.0).expect("a finite amount is legal");
    let deficit = Dollars::new(-10.0).expect("a finite negative amount is legal");

    assert_eq!(smaller - larger, deficit);
}

#[test]
fn dollars_negate_flips_the_sign() {
    let amount = Dollars::new(12.25).expect("a finite amount is legal");
    let opposite = Dollars::new(-12.25).expect("a finite negative amount is legal");

    assert_eq!(-amount, opposite);
    assert_eq!(-opposite, amount);
}

/// Scaling by a dimensionless factor reads the same in either order, so a
/// weighted amount can be written the way it would be on paper.
#[test]
fn dollars_scale_by_a_dimensionless_factor_in_either_order() {
    let amount = Dollars::new(50.0).expect("a finite amount is legal");
    let half = Dollars::new(25.0).expect("a finite amount is legal");

    assert_eq!(amount * 0.5, half);
    assert_eq!(0.5 * amount, half);
}

/// Dividing by a count is how a total of amounts becomes an average, which is
/// the operation every sampled estimate ends with.
#[test]
fn dollars_divide_by_a_dimensionless_factor() {
    let total = Dollars::new(30.0).expect("a finite amount is legal");
    let average = Dollars::new(7.5).expect("a finite amount is legal");

    assert_eq!(total / 4.0, average);
}

/// `f64` has no total order, so the extremes are spelled out on the type rather
/// than derived from `Ord`. Both argument orders are checked because a
/// transposed implementation passes one and fails the other.
#[test]
fn dollars_max_and_min_pick_the_extremes() {
    let smaller = Dollars::new(-3.0).expect("a finite negative amount is legal");
    let larger = Dollars::new(8.0).expect("a finite amount is legal");

    assert_eq!(smaller.max(larger), larger);
    assert_eq!(larger.max(smaller), larger);
    assert_eq!(smaller.min(larger), smaller);
    assert_eq!(larger.min(smaller), smaller);
}

/// Totalling a sample is the first half of averaging it, and the sample may be
/// owned or borrowed depending on who is holding it, so `Sum` exists for both.
#[test]
fn dollars_sum_over_an_iterator_totals_the_amounts() {
    let amounts = [
        Dollars::new(1.5).expect("a finite amount is legal"),
        Dollars::new(-0.5).expect("a finite negative amount is legal"),
        Dollars::new(4.0).expect("a finite amount is legal"),
    ];
    let total = Dollars::new(5.0).expect("a finite amount is legal");

    let borrowed: Dollars = amounts.iter().sum();
    let owned: Dollars = amounts.into_iter().sum();

    assert_eq!(borrowed, total);
    assert_eq!(owned, total);
}

/// `ZERO` is what an empty total comes to and what leaves an amount unchanged,
/// which is what makes it usable as the seed of a reduction.
#[test]
fn dollars_zero_is_the_additive_identity() {
    let amount = Dollars::new(17.75).expect("a finite amount is legal");
    let nothing: Dollars = core::iter::empty::<Dollars>().sum();

    assert_eq!(amount + Dollars::ZERO, amount);
    assert_eq!(Dollars::ZERO + amount, amount);
    assert_eq!(nothing, Dollars::ZERO);
    assert_eq!(Dollars::default(), Dollars::ZERO);
}

/// The compound assignments are what a running total in a reduction uses, so
/// they have to agree with the operators they abbreviate.
#[test]
fn dollars_accumulate_in_place() {
    let mut running = Dollars::ZERO;
    running += Dollars::new(10.0).expect("a finite amount is legal");
    running -= Dollars::new(2.5).expect("a finite amount is legal");

    assert_eq!(
        running,
        Dollars::new(7.5).expect("a finite amount is legal")
    );
}

/// "A strike is positive" is a claim about a contract rather than about the
/// dollar amount, so it is the contract's constructor that enforces it.
#[test]
fn european_option_rejects_a_non_positive_strike() {
    let expiry = TimeToExpiry::new(1.0).expect("a positive time to expiry is legal");
    let negative = Dollars::new(-1.0).expect("a finite negative amount is legal");

    assert!(matches!(
        EuropeanOption::new(OptionKind::Call, Dollars::ZERO, expiry),
        Err(DomainError::StrikeNotPositive { .. })
    ));
    assert!(matches!(
        EuropeanOption::new(OptionKind::Put, negative, expiry),
        Err(DomainError::StrikeNotPositive { .. })
    ));
}

/// The mirror claim for a market: a spot of zero or below is not a market, and
/// the market's constructor is where that is caught.
#[test]
fn market_state_rejects_a_non_positive_spot() {
    let volatility = Volatility::new(0.2).expect("an ordinary volatility is legal");
    let rate = RiskFreeRate::new(0.03).expect("an ordinary rate is legal");
    let negative = Dollars::new(-0.01).expect("a finite negative amount is legal");

    assert!(matches!(
        MarketState::new(Dollars::ZERO, volatility, rate),
        Err(DomainError::SpotNotPositive { .. })
    ));
    assert!(matches!(
        MarketState::new(negative, volatility, rate),
        Err(DomainError::SpotNotPositive { .. })
    ));
}

/// The boundary rather than a value near it: an accidental `<` for `<=` in the
/// spot check is invisible everywhere else.
#[test]
fn market_state_accepts_the_smallest_positive_spot() {
    let spot = Dollars::new(f64::MIN_POSITIVE).expect("the smallest positive f64 is finite");
    let market = MarketState::new(
        spot,
        Volatility::new(0.2).expect("an ordinary volatility is legal"),
        RiskFreeRate::new(0.03).expect("an ordinary rate is legal"),
    )
    .expect("the smallest positive f64 is a legal spot");

    assert!(market.spot() > Dollars::ZERO);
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

/// Applying a factor to a cash amount is what a discount factor is for, so the
/// multiplication is available in either order and stays in dollars.
#[test]
fn a_discount_factor_scales_a_cash_amount_in_either_order() {
    let factor = DiscountFactor::new(0.5).expect("a positive factor is legal");
    let amount = Dollars::new(100.0).expect("a finite amount is legal");
    let discounted = Dollars::new(50.0).expect("a finite amount is legal");

    assert_eq!(factor * amount, discounted);
    assert_eq!(amount * factor, discounted);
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
        Dollars::new(1.0).expect("a finite amount is legal"),
        Volatility::new(0.0).expect("zero volatility is legal"),
        RiskFreeRate::new(RiskFreeRate::MINIMUM).expect("the band boundary is legal"),
    )
    .expect("a positive spot is a legal market");
    assert!(market.spot() > Dollars::ZERO);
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
    EuropeanOption::new(
        kind,
        Dollars::new(strike)?,
        TimeToExpiry::new(time_to_expiry)?,
    )
}
