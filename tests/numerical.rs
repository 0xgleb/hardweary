//! Numerical edge cases: the corners of the parameter space where a formula
//! that is right in the middle of the range stops being right.
//!
//! # The table is the point
//!
//! Every case lives in one row of [`EDGE_CASES`], so adding a regime is one
//! line and every assertion below automatically covers it. The alternative --
//! one hand-written test per corner -- guarantees that the next corner someone
//! finds gets asserted in only the one place they were looking.
//!
//! # What is checked today
//!
//! `edge_case_table_is_well_formed` runs today and is not `#[ignore]`d. It
//! proves the table itself is sound: every row constructs valid domain values,
//! and every row has a distinct name. A fixture table that silently contains an
//! invalid row would make every ignored test below fail for the wrong reason
//! the day it is switched on.
//!
//! Everything else waits on the analytic model or the estimator and names what
//! it waits on.

use hardweary::compute::cpu;
use hardweary::domain::{
    DomainError, EuropeanOption, MarketState, OptionKind, RiskFreeRate, Spot, Strike, TimeToExpiry,
    Volatility,
};
use hardweary::models::{SimulationConfig, black_scholes};
use hardweary::testing::tolerance::Tolerance;

/// One corner of the parameter space, stored as raw numbers so the table can be
/// a `const`.
struct EdgeCase {
    name: &'static str,
    kind: OptionKind,
    spot: f64,
    strike: f64,
    volatility: f64,
    rate: f64,
    time_to_expiry: f64,
}

/// The corners every assertion in this file sweeps over.
///
/// Add a row to cover a new regime; do not add a test.
///
/// A `static` rather than a `const` so that a row can be borrowed for as long as
/// a test needs it: a `const` is substituted at each use site, so a reference
/// into it would point at a temporary.
static EDGE_CASES: [EdgeCase; 9] = [
    EdgeCase {
        name: "at_the_money_reference",
        kind: OptionKind::Call,
        spot: 100.0,
        strike: 100.0,
        volatility: 0.2,
        rate: 0.03,
        time_to_expiry: 1.0,
    },
    EdgeCase {
        name: "near_expiry",
        kind: OptionKind::Call,
        spot: 100.0,
        strike: 100.0,
        volatility: 0.2,
        rate: 0.03,
        time_to_expiry: 1e-6,
    },
    EdgeCase {
        name: "expiring_now",
        kind: OptionKind::Put,
        spot: 100.0,
        strike: 110.0,
        volatility: 0.2,
        rate: 0.03,
        time_to_expiry: 0.0,
    },
    EdgeCase {
        name: "near_zero_volatility",
        kind: OptionKind::Call,
        spot: 100.0,
        strike: 90.0,
        volatility: 1e-8,
        rate: 0.03,
        time_to_expiry: 1.0,
    },
    EdgeCase {
        name: "zero_volatility",
        kind: OptionKind::Call,
        spot: 100.0,
        strike: 90.0,
        volatility: 0.0,
        rate: 0.03,
        time_to_expiry: 1.0,
    },
    EdgeCase {
        name: "very_high_volatility",
        kind: OptionKind::Call,
        spot: 100.0,
        strike: 100.0,
        volatility: 5.0,
        rate: 0.03,
        time_to_expiry: 1.0,
    },
    EdgeCase {
        name: "deep_in_the_money_call",
        kind: OptionKind::Call,
        spot: 1_000.0,
        strike: 1.0,
        volatility: 0.2,
        rate: 0.03,
        time_to_expiry: 1.0,
    },
    EdgeCase {
        name: "deep_out_of_the_money_call",
        kind: OptionKind::Call,
        spot: 1.0,
        strike: 1_000.0,
        volatility: 0.2,
        rate: 0.03,
        time_to_expiry: 1.0,
    },
    EdgeCase {
        name: "very_large_spot_and_strike",
        kind: OptionKind::Put,
        spot: 1e9,
        strike: 1.1e9,
        volatility: 0.2,
        rate: 0.03,
        time_to_expiry: 1.0,
    },
];

/// The path counts the convergence test walks up.
///
/// Each is four times the previous, because the standard error of a Monte Carlo
/// mean falls as one over the square root of the count: quadrupling the paths
/// should roughly halve the error, which is a big enough step to see through the
/// noise of a single run.
const CONVERGENCE_PATH_COUNTS: [usize; 4] = [1_000, 4_000, 16_000, 64_000];

const SEED: u64 = 20_240_101;
const STEPS: usize = 1;
const SIGMAS: f64 = 4.0;

/// The one test in this file that runs today.
///
/// It asserts the fixture table is well formed: every row is inside the domain,
/// and no two rows share a name. Both failures are silent otherwise -- an
/// invalid row would make an ignored test fail for a reason that has nothing to
/// do with the code under test, and duplicate names make a failure report
/// ambiguous about which corner broke.
#[test]
fn edge_case_table_is_well_formed() {
    for case in &EDGE_CASES {
        assert!(
            build(case).is_ok(),
            "edge case {name} does not construct valid domain values",
            name = case.name
        );
    }

    let mut names: Vec<&str> = EDGE_CASES.iter().map(|case| case.name).collect();
    let total = names.len();
    names.sort_unstable();
    names.dedup();
    assert_eq!(
        names.len(),
        total,
        "the edge case table uses the same name twice"
    );
}

/// No NaN, no infinity, anywhere in the valid parameter domain.
///
/// This is the cheapest possible check and the one most likely to fire: a
/// division by a volatility that went to zero, or a logarithm of a ratio that
/// underflowed, produces a non-finite number long before it produces a wrong
/// one, and a non-finite price poisons every average it is ever included in.
#[test]
#[ignore = "needs models::black_scholes::price"]
fn analytic_price_is_finite_at_every_edge_case() {
    for case in &EDGE_CASES {
        let (option, market) = build(case).expect("the table is well formed");
        let price = black_scholes::price(&option, &market);
        assert!(
            price.get().is_finite(),
            "edge case {name} produced a non-finite price",
            name = case.name
        );
    }
}

/// The same check for the sensitivities, which involve more division than the
/// price does and therefore fail earlier.
#[test]
#[ignore = "needs models::black_scholes::greeks"]
fn greeks_are_finite_at_every_edge_case() {
    for case in &EDGE_CASES {
        let (option, market) = build(case).expect("the table is well formed");
        let greeks = black_scholes::greeks(&option, &market);
        for (label, value) in [
            ("delta", greeks.delta),
            ("gamma", greeks.gamma),
            ("vega", greeks.vega),
            ("theta", greeks.theta),
            ("rho", greeks.rho),
        ] {
            assert!(
                value.is_finite(),
                "edge case {name} produced a non-finite {label}",
                name = case.name
            );
        }
    }
}

/// A contract with no time left is worth exactly its payoff, at every corner.
#[test]
#[ignore = "needs models::black_scholes::price and EuropeanOption::payoff"]
fn expiring_contracts_are_worth_their_payoff() {
    for case in &EDGE_CASES {
        let (option, market) = build(case).expect("the table is well formed");
        let expiring = expiring_now(&option).expect("zero is a legal time to expiry");
        let price = black_scholes::price(&expiring, &market);
        let payoff = expiring.payoff(market.spot());
        let tolerance = Tolerance::Absolute(1e-9 * market.spot().get());
        assert!(
            tolerance.matches(price.get(), payoff.get()),
            "edge case {name}: {description}",
            name = case.name,
            description = tolerance.describe_mismatch(price.get(), payoff.get())
        );
    }
}

/// With no volatility there is no randomness, so the two routes are computing
/// the same deterministic number by different means and must agree far more
/// tightly than a stochastic comparison would demand.
///
/// This isolates the deterministic half of the estimator -- the discounting and
/// the payoff -- from the half that depends on the random stream.
#[test]
#[ignore = "needs models::black_scholes::price and compute::cpu::price_sequential"]
fn zero_volatility_prices_agree_between_the_two_routes() {
    let case = find("zero_volatility").expect("the table contains a zero-volatility row");
    let (option, market) = build(case).expect("the table is well formed");
    let config = SimulationConfig::new(SEED, 1_000, STEPS).expect("the config is valid");

    let reference = black_scholes::price(&option, &market);
    let estimate = cpu::price_sequential(&option, &market, &config);

    let tolerance = Tolerance::Relative(1e-12);
    assert!(
        tolerance.matches(estimate.price().get(), reference.get()),
        "{description}",
        description = tolerance.describe_mismatch(estimate.price().get(), reference.get())
    );
}

/// Convergence: the estimate's distance from the exact answer shrinks as the
/// path count grows.
///
/// The assertion is not that the error falls monotonically -- it will not, it is
/// a random variable -- but that every run lands within its own reported error
/// of the truth, and that the reported error itself falls. An estimator whose
/// error stops falling has correlated paths, and one whose error falls while the
/// answer drifts has a bias.
#[test]
#[ignore = "needs models::black_scholes::price and compute::cpu::price_sequential"]
fn monte_carlo_error_shrinks_as_paths_increase() {
    let case = find("at_the_money_reference").expect("the table contains the reference row");
    let (option, market) = build(case).expect("the table is well formed");
    let reference = black_scholes::price(&option, &market);

    let mut previous_standard_error = f64::INFINITY;
    for paths in CONVERGENCE_PATH_COUNTS {
        let config = SimulationConfig::new(SEED, paths, STEPS).expect("the config is valid");
        let estimate = cpu::price_sequential(&option, &market, &config);

        let tolerance = Tolerance::Statistical {
            standard_error: estimate.standard_error(),
            sigmas: SIGMAS,
        };
        assert!(
            tolerance.matches(estimate.price().get(), reference.get()),
            "at {paths} paths: {description}",
            description = tolerance.describe_mismatch(estimate.price().get(), reference.get())
        );
        assert!(
            estimate.standard_error() < previous_standard_error,
            "the standard error did not fall on the way to {paths} paths"
        );
        previous_standard_error = estimate.standard_error();
    }
}

/// A call so far out of the money that exercise is effectively impossible is
/// worth almost nothing, and a call so far in that exercise is certain is worth
/// at least what exercising it would yield.
///
/// These two bounds catch the sign errors and the missing discount factors that
/// a mid-range test happily prices right through.
#[test]
#[ignore = "needs models::black_scholes::price"]
fn deep_moneyness_prices_respect_their_bounds() {
    let out = find("deep_out_of_the_money_call").expect("the table contains the row");
    let (out_option, out_market) = build(out).expect("the table is well formed");
    let out_price = black_scholes::price(&out_option, &out_market);
    assert!(
        out_price.get() < 1e-6,
        "a deeply out of the money call was worth {value}",
        value = out_price.get()
    );

    let deep_in = find("deep_in_the_money_call").expect("the table contains the row");
    let (in_option, in_market) = build(deep_in).expect("the table is well formed");
    let in_price = black_scholes::price(&in_option, &in_market);
    let floor = in_market.spot().get() - in_option.strike().get();
    assert!(
        in_price.get() >= floor,
        "a deeply in the money call was worth {value}, below its intrinsic floor of {floor}",
        value = in_price.get()
    );
}

/// Parses one row of [`EDGE_CASES`] into domain values.
fn build(case: &EdgeCase) -> Result<(EuropeanOption, MarketState), DomainError> {
    let option = EuropeanOption::new(
        case.kind,
        Strike::new(case.strike)?,
        TimeToExpiry::new(case.time_to_expiry)?,
    );
    let market = MarketState::new(
        Spot::new(case.spot)?,
        Volatility::new(case.volatility)?,
        RiskFreeRate::new(case.rate)?,
    );
    Ok((option, market))
}

/// The row with the given name, for a test that is about one particular corner.
fn find(name: &str) -> Option<&'static EdgeCase> {
    EDGE_CASES.iter().find(|case| case.name == name)
}

/// The same contract with no time left.
fn expiring_now(option: &EuropeanOption) -> Result<EuropeanOption, DomainError> {
    Ok(EuropeanOption::new(
        option.kind(),
        option.strike(),
        TimeToExpiry::new(0.0)?,
    ))
}
