//! Property tests: the facts that are supposed to hold for every contract and
//! every market, rather than for three hand-picked numbers.
//!
//! # Which of these pass today
//!
//! One does. `generated_inputs_satisfy_their_domain_invariants` exercises only
//! `testing::strategies` and the domain constructors, both of which are
//! implemented, and it is not `#[ignore]`d -- it is the proof that the property
//! harness itself works, so that an empty run cannot be mistaken for a passing
//! one.
//!
//! Everything else is `#[ignore]`d with a reason naming the function that has
//! to exist first. Removing the `#[ignore]` is part of implementing that
//! function, not a follow-up chore.
//!
//! # Determinism and persisted failures
//!
//! Every block below runs under a fixed `rng_seed`, so two runs on the same
//! commit generate the same inputs. `PROPTEST_RNG_SEED` in the environment
//! overrides it, which is the intended escape hatch for widening the search
//! deliberately -- if it is set in CI, the suite is no longer reproducible.
//!
//! When a property does fail, proptest writes the shrunk counterexample to
//! `proptest-regressions/properties.txt` next to this file. **Commit that
//! file.** It is a regression test that costs nothing to keep and replays the
//! exact input that broke, seed or no seed. Deleting it throws away the only
//! record of a bug that has already been found once.

use hardweary::domain::{
    Dollars, DomainError, EuropeanOption, ExerciseStyle, MarketState, OptionKind, Rate, Volatility,
    Years,
};
use hardweary::models::black_scholes;
use hardweary::testing::strategies;
use hardweary::testing::tolerance::Tolerance;
use proptest::prelude::*;
use proptest::test_runner::RngSeed;

/// The seed every property block runs under.
const SEED: u64 = 20_240_101;

/// How many cases the default profile runs. Raise it with `PROPTEST_CASES` for
/// a deeper sweep rather than editing this number for a one-off run.
const CASES: u32 = 256;

proptest! {
    #![proptest_config(deterministic_config())]

    /// The one property in this file that passes today.
    ///
    /// It asserts that every value the generators emit survives a round trip
    /// through the constructor that validates it. That is deliberately close to
    /// tautological -- the strategies are built from those constructors -- and
    /// it is still worth having, because it fails loudly if a generator is ever
    /// rewritten to build a domain value by some other route.
    #[test]
    fn generated_inputs_satisfy_their_domain_invariants(
        (option, market) in strategies::european_option_and_market(&strategies::InputRanges::default()),
    ) {
        prop_assert!(MarketState::new(
            market.spot(),
            market.volatility(),
            market.risk_free()
        )
        .is_ok());
        prop_assert!(
            EuropeanOption::new(option.kind(), option.strike(), option.until_expiry()).is_ok()
        );
        prop_assert!(Volatility::new(market.volatility().get()).is_ok());
        prop_assert!(Rate::new(market.risk_free().get()).is_ok());
        prop_assert!(Years::new(option.until_expiry().get()).is_ok());
        prop_assert_eq!(option.exercise_style(), ExerciseStyle::European);
    }

    /// The holder of an option is never obliged to exercise, so its value has a
    /// floor of zero.
    ///
    /// `Dollars` deliberately admits a negative amount -- an intermediate that
    /// crosses zero is a real cash figure, and forbidding it would forbid the
    /// arithmetic the model is made of. Nothing in the type system therefore
    /// stands between a sign error in the formula and a call that is worth less
    /// than nothing; this property is the only thing that does.
    #[test]
    fn call_price_is_never_negative(
        (option, market) in strategies::european_option_and_market(&strategies::InputRanges::default()),
    ) {
        let call = as_call(&option).expect("relabelling a legal contract keeps it legal");
        let price = black_scholes::price(&call, &market);
        prop_assert!(price >= Dollars::ZERO, "a call was worth {price:?}");
    }

    #[test]
    fn put_price_is_never_negative(
        (option, market) in strategies::european_option_and_market(&strategies::InputRanges::default()),
    ) {
        let put = as_put(&option).expect("relabelling a legal contract keeps it legal");
        let price = black_scholes::price(&put, &market);
        prop_assert!(price >= Dollars::ZERO, "a put was worth {price:?}");
    }

    /// A call can never be worth more than the asset it lets you buy: owning
    /// the underlying outright dominates the right to buy it.
    #[test]
    fn call_price_never_exceeds_spot(
        (option, market) in strategies::european_option_and_market(&strategies::InputRanges::default()),
    ) {
        let call = as_call(&option).expect("relabelling a legal contract keeps it legal");
        let price = black_scholes::price(&call, &market);
        prop_assert!(
            price <= market.spot(),
            "a call worth {price:?} exceeded a spot of {spot:?}",
            spot = market.spot()
        );
    }

    /// A call gets more valuable as the underlying rises. Non-strict, because
    /// far enough out of the money the price is zero on both sides.
    #[test]
    fn call_price_is_nondecreasing_in_spot(
        (option, market) in strategies::european_option_and_market(&strategies::InputRanges::default()),
        other_spot in strategies::spot(&strategies::InputRanges::default()),
    ) {
        let call = as_call(&option).expect("relabelling a legal contract keeps it legal");
        let (lower, higher) = order_by_spot(market, other_spot)
            .expect("a generated spot makes a legal market");
        let lower_price = black_scholes::price(&call, &lower);
        let higher_price = black_scholes::price(&call, &higher);
        prop_assert!(
            higher_price >= lower_price,
            "a call fell from {lower_price:?} to {higher_price:?} as the spot rose"
        );
    }

    /// The mirror image: a put gets less valuable as the underlying rises.
    #[test]
    fn put_price_is_nonincreasing_in_spot(
        (option, market) in strategies::european_option_and_market(&strategies::InputRanges::default()),
        other_spot in strategies::spot(&strategies::InputRanges::default()),
    ) {
        let put = as_put(&option).expect("relabelling a legal contract keeps it legal");
        let (lower, higher) = order_by_spot(market, other_spot)
            .expect("a generated spot makes a legal market");
        let lower_price = black_scholes::price(&put, &lower);
        let higher_price = black_scholes::price(&put, &higher);
        prop_assert!(
            higher_price <= lower_price,
            "a put rose from {lower_price:?} to {higher_price:?} as the spot rose"
        );
    }

    /// More uncertainty is worth more to the holder of either kind, because the
    /// downside is already capped at losing the premium.
    #[test]
    fn call_price_is_nondecreasing_in_volatility(
        (option, market) in strategies::european_option_and_market(&strategies::InputRanges::default()),
        other_volatility in strategies::volatility(&strategies::InputRanges::default()),
    ) {
        let call = as_call(&option).expect("relabelling a legal contract keeps it legal");
        let (calmer, wilder) = order_by_volatility(market, other_volatility)
            .expect("a generated volatility keeps the market legal");
        let calmer_price = black_scholes::price(&call, &calmer);
        let wilder_price = black_scholes::price(&call, &wilder);
        prop_assert!(
            wilder_price >= calmer_price,
            "a call fell from {calmer_price:?} to {wilder_price:?} as volatility rose"
        );
    }

    #[test]
    fn put_price_is_nondecreasing_in_volatility(
        (option, market) in strategies::european_option_and_market(&strategies::InputRanges::default()),
        other_volatility in strategies::volatility(&strategies::InputRanges::default()),
    ) {
        let put = as_put(&option).expect("relabelling a legal contract keeps it legal");
        let (calmer, wilder) = order_by_volatility(market, other_volatility)
            .expect("a generated volatility keeps the market legal");
        let calmer_price = black_scholes::price(&put, &calmer);
        let wilder_price = black_scholes::price(&put, &wilder);
        prop_assert!(
            wilder_price >= calmer_price,
            "a put fell from {calmer_price:?} to {wilder_price:?} as volatility rose"
        );
    }

    /// With no time left there is no optionality: the price is the payoff.
    ///
    /// This is the identity that ties the analytic model to the function every
    /// Monte Carlo path is averaged over, so a disagreement here means one of
    /// the two is wrong about what the contract is.
    #[test]
    fn price_at_expiry_equals_intrinsic_payoff(
        (option, market) in strategies::european_option_and_market(&strategies::InputRanges::default()),
    ) {
        let expiring = expiring_now(&option).expect("zero is a legal time to expiry");
        let price = black_scholes::price(&expiring, &market);
        let payoff = expiring.payoff(market.spot());
        let tolerance = Tolerance::Absolute(intrinsic_budget(&market));
        prop_assert!(
            tolerance.matches(price.get(), payoff.get()),
            "{description}",
            description = tolerance.describe_mismatch(price.get(), payoff.get())
        );
    }

    /// Buying a call and selling a put at the same strike replicates a forward,
    /// so the two prices are linked by a no-arbitrage relation that holds to
    /// machine precision and not merely approximately.
    ///
    /// The tolerance is absolute rather than relative because both sides
    /// legitimately cancel to near zero at the money, where a relative budget
    /// would silently demand exactness.
    #[test]
    fn put_call_parity_holds(
        (option, market) in strategies::european_option_and_market(&strategies::InputRanges::default()),
    ) {
        let call = as_call(&option).expect("relabelling a legal contract keeps it legal");
        let put = as_put(&option).expect("relabelling a legal contract keeps it legal");
        let call_price = black_scholes::price(&call, &market);
        let put_price = black_scholes::price(&put, &market);

        let option_gap = (call_price - put_price).get();
        let forward_gap = (market.spot() - discounted_strike(&option, &market)).get();

        let tolerance = Tolerance::Absolute(intrinsic_budget(&market));
        prop_assert!(
            tolerance.matches(option_gap, forward_gap),
            "{description}",
            description = tolerance.describe_mismatch(option_gap, forward_gap)
        );
    }

    /// A call is worth at least what you would make by exercising it against
    /// the forward: buying the call and lending the discounted strike dominates
    /// holding the underlying, so anything less is free money.
    ///
    /// This is the property that a stub cannot fake. Every other price
    /// property in this file constrains the *shape* of the surface -- signs,
    /// bounds, monotonicity -- and a pricer that returns zero everywhere
    /// satisfies all of them, because zero is non-negative, below the spot, and
    /// perfectly monotonic. This one constrains the *level*, and zero fails it
    /// the moment the contract is in the money against the forward.
    #[test]
    fn call_price_is_at_least_its_discounted_intrinsic_value(
        (option, market) in strategies::european_option_and_market(&strategies::InputRanges::default()),
    ) {
        let call = as_call(&option).expect("relabelling a legal contract keeps it legal");
        let price = black_scholes::price(&call, &market);
        let floor = (market.spot() - discounted_strike(&option, &market)).max(Dollars::ZERO);

        prop_assert!(
            price.get() >= floor.get() - intrinsic_budget(&market),
            "a call worth {price:?} fell below its no-arbitrage floor of {floor:?}"
        );
    }

    /// The mirror bound for a put: lending the spot and buying the put dominates
    /// holding the discounted strike.
    #[test]
    fn put_price_is_at_least_its_discounted_intrinsic_value(
        (option, market) in strategies::european_option_and_market(&strategies::InputRanges::default()),
    ) {
        let put = as_put(&option).expect("relabelling a legal contract keeps it legal");
        let price = black_scholes::price(&put, &market);
        let floor = (discounted_strike(&option, &market) - market.spot()).max(Dollars::ZERO);

        prop_assert!(
            price.get() >= floor.get() - intrinsic_budget(&market),
            "a put worth {price:?} fell below its no-arbitrage floor of {floor:?}"
        );
    }
}

/// The strike discounted back to today, computed here rather than through
/// `domain::discount_factor` so that these properties do not wait on it.
///
/// Switch this to `option.strike() * discount_factor(market.risk_free(),
/// option.until_expiry())` once that function exists -- the two must agree, and
/// having these tests already passing is what will tell you it does.
fn discounted_strike(option: &EuropeanOption, market: &MarketState) -> Dollars {
    option.strike() * f64::exp(-(market.risk_free() * option.until_expiry()))
}

/// The proptest configuration every block in this file shares.
///
/// A fixed seed is what separates a property test from a lottery: without one,
/// a failure that appears in CI cannot be reproduced locally, and a property
/// that is broken for one input in a thousand passes most of the time.
fn deterministic_config() -> ProptestConfig {
    ProptestConfig {
        cases: CASES,
        rng_seed: RngSeed::Fixed(SEED),
        ..ProptestConfig::default()
    }
}

/// The same contract as a call, so that a kind-specific property can quantify
/// over every generated strike and expiry rather than over half of them.
///
/// Fallible rather than panicking because the crate forbids `expect` outside a
/// test function, and these helpers are not ones -- the properties are. The
/// strike comes from a contract that already exists, so the failure branch is
/// unreachable in practice and the callers say so.
fn as_call(option: &EuropeanOption) -> Result<EuropeanOption, DomainError> {
    EuropeanOption::new(OptionKind::Call, option.strike(), option.until_expiry())
}

/// The same contract as a put.
fn as_put(option: &EuropeanOption) -> Result<EuropeanOption, DomainError> {
    EuropeanOption::new(OptionKind::Put, option.strike(), option.until_expiry())
}

/// The same contract with no time left.
fn expiring_now(option: &EuropeanOption) -> Result<EuropeanOption, DomainError> {
    EuropeanOption::new(option.kind(), option.strike(), Years::ZERO)
}

/// The market and a copy of it at `other_spot`, returned lower spot first.
///
/// Ordering the pair here rather than in each property is what lets a
/// monotonicity assertion read as one inequality instead of a branch.
fn order_by_spot(
    market: MarketState,
    other_spot: Dollars,
) -> Result<(MarketState, MarketState), DomainError> {
    let other = MarketState::new(other_spot, market.volatility(), market.risk_free())?;
    Ok(if other_spot >= market.spot() {
        (market, other)
    } else {
        (other, market)
    })
}

/// The market and a copy of it at `other_volatility`, calmer first.
fn order_by_volatility(
    market: MarketState,
    other_volatility: Volatility,
) -> Result<(MarketState, MarketState), DomainError> {
    let other = MarketState::new(market.spot(), other_volatility, market.risk_free())?;
    Ok(if other_volatility >= market.volatility() {
        (market, other)
    } else {
        (other, market)
    })
}

/// An absolute budget scaled to the size of the numbers being compared.
///
/// A fixed epsilon is wrong in both directions across the generated range: at a
/// spot of 1 it is far too loose, and at a spot of 1000 it demands more digits
/// than the subtraction has left. Scaling by the spot keeps the budget at a
/// constant number of significant digits.
fn intrinsic_budget(market: &MarketState) -> f64 {
    1e-9 * market.spot().get()
}
