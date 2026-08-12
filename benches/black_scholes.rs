//! Benchmarks for the closed-form analytic model.
//!
//! # These benchmarks panic today, on purpose
//!
//! `black_scholes::price` and `black_scholes::greeks` are `todo!()`. Running
//! `cargo bench --bench black_scholes` therefore panics on the first
//! measurement. That is the intended state: these are real measurement targets
//! waiting for an implementation, not placeholders to be filled in later. They
//! start reporting numbers the moment the analytic model exists, and until then
//! their failure is a reminder of which task is next.
//!
//! # What is measured
//!
//! One benchmark per parameter set per function. The parameter sets are chosen
//! so that a regression shows up where it would actually happen: an at-the-money
//! contract is the common case, the deep in and out of the money cases exercise
//! the tails of the cumulative normal, and the near-expiry case is where the
//! time-scaled terms get small and a naive implementation loses precision or
//! branches differently.
//!
//! Every input and every result passes through `std::hint::black_box`, so the
//! optimiser cannot hoist the call out of the loop or fold the answer into a
//! constant.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use hardweary::domain::{
    Dollars, DomainError, EuropeanOption, MarketState, OptionKind, RiskFreeRate, TimeToExpiry,
    Volatility,
};
use hardweary::models::black_scholes;

/// A named point in the parameter space, stored as raw numbers so the table can
/// be a `const` and so adding a case is one line.
struct Scenario {
    name: &'static str,
    kind: OptionKind,
    spot: f64,
    strike: f64,
    volatility: f64,
    rate: f64,
    time_to_expiry: f64,
}

/// The parameter sets both benchmark groups sweep over.
const SCENARIOS: [Scenario; 5] = [
    Scenario {
        name: "at_the_money",
        kind: OptionKind::Call,
        spot: 100.0,
        strike: 100.0,
        volatility: 0.2,
        rate: 0.03,
        time_to_expiry: 1.0,
    },
    Scenario {
        name: "deep_in_the_money_call",
        kind: OptionKind::Call,
        spot: 200.0,
        strike: 50.0,
        volatility: 0.2,
        rate: 0.03,
        time_to_expiry: 1.0,
    },
    Scenario {
        name: "deep_out_of_the_money_call",
        kind: OptionKind::Call,
        spot: 50.0,
        strike: 200.0,
        volatility: 0.2,
        rate: 0.03,
        time_to_expiry: 1.0,
    },
    Scenario {
        name: "near_expiry_put",
        kind: OptionKind::Put,
        spot: 100.0,
        strike: 100.0,
        volatility: 0.2,
        rate: 0.03,
        time_to_expiry: 0.001,
    },
    Scenario {
        name: "high_volatility_put",
        kind: OptionKind::Put,
        spot: 100.0,
        strike: 120.0,
        volatility: 1.5,
        rate: 0.03,
        time_to_expiry: 2.0,
    },
];

fn price(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("black_scholes_price");
    for scenario in &SCENARIOS {
        let Ok((option, market)) = build(scenario) else {
            report_invalid(scenario);
            continue;
        };
        group.bench_function(scenario.name, |bencher| {
            bencher
                .iter(|| black_box(black_scholes::price(black_box(&option), black_box(&market))));
        });
    }
    group.finish();
}

fn greeks(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("black_scholes_greeks");
    for scenario in &SCENARIOS {
        let Ok((option, market)) = build(scenario) else {
            report_invalid(scenario);
            continue;
        };
        group.bench_function(scenario.name, |bencher| {
            bencher.iter(|| {
                black_box(black_scholes::greeks(
                    black_box(&option),
                    black_box(&market),
                ))
            });
        });
    }
    group.finish();
}

/// Parses one row of [`SCENARIOS`] into domain values.
///
/// A benchmark harness must not panic on setup -- the crate forbids `unwrap`
/// outside tests, and a benchmark that aborts the process on a bad constant
/// tells you nothing about the constant. A malformed row is reported and
/// skipped instead.
fn build(scenario: &Scenario) -> Result<(EuropeanOption, MarketState), DomainError> {
    let option = EuropeanOption::new(
        scenario.kind,
        Dollars::new(scenario.strike)?,
        TimeToExpiry::new(scenario.time_to_expiry)?,
    )?;
    let market = MarketState::new(
        Dollars::new(scenario.spot)?,
        Volatility::new(scenario.volatility)?,
        RiskFreeRate::new(scenario.rate)?,
    )?;
    Ok((option, market))
}

fn report_invalid(scenario: &Scenario) {
    eprintln!(
        "benchmark scenario {name} is outside the domain and was skipped",
        name = scenario.name
    );
}

criterion_group!(benches, price, greeks);
criterion_main!(benches);
