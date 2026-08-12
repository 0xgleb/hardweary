//! Benchmarks for the CPU Monte Carlo estimators, sequential and parallel.
//!
//! # These benchmarks panic today, on purpose
//!
//! `compute::cpu::price_sequential` and `compute::cpu::price_parallel` are
//! `todo!()`. Running `cargo bench --bench monte_carlo` therefore panics on the
//! first measurement. That is the intended state: these are real measurement
//! targets waiting for an implementation, not placeholders. The moment the
//! sequential estimator exists it has a number, and the moment the parallel one
//! exists the two appear side by side at every path count.
//!
//! # What is measured
//!
//! One benchmark group sweeping the path count. Both backends are benched at
//! each count, so the sweep answers the two questions worth asking about a
//! parallel estimator at once: does it scale with the work, and does it beat
//! the sequential version at a size anyone runs.
//!
//! The group sets `Throughput::Elements(paths)`, so criterion reports
//! paths/second rather than only wall-clock time. Wall-clock alone hides the
//! interesting failure: a run that takes ten times as long for ten times the
//! paths is fine, and one that takes twelve times as long is not, but both look
//! like "slower" on a time axis.
//!
//! To measure path-steps/second instead -- the right unit once `steps` is
//! greater than one, because a path with 250 steps is 250 times the work of a
//! single-step path -- change the throughput line to
//! `Throughput::Elements(paths * steps)`. Keep one convention per run;
//! criterion compares a saved baseline against whatever unit the current run
//! declares, and switching units silently invalidates the comparison.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use hardweary::compute::cpu;
use hardweary::domain::{
    Dollars, DomainError, EuropeanOption, MarketState, OptionKind, RiskFreeRate, TimeToExpiry,
    Volatility,
};
use hardweary::models::SimulationConfig;

/// The seed every measurement runs under.
///
/// Fixed rather than random so that two runs of the benchmark do the same
/// arithmetic. A Monte Carlo estimator whose path count is fixed but whose
/// stream is not has a run-to-run variance that swamps the effect any
/// optimisation would have.
const SEED: u64 = 20_240_101;

/// A European payoff depends only on the terminal spot, so one step is enough
/// to price it. Raise this to study discretisation error, and switch the
/// throughput unit to path-steps when you do.
const STEPS: usize = 1;

/// The path counts the sweep covers.
///
/// Stored as `u32` so that both conversions the benchmark needs are
/// infallible-by-inspection: `u64::from` for the throughput figure, and a
/// checked `usize::try_from` for the simulation config.
const PATH_COUNTS: [u32; 4] = [1_000, 10_000, 100_000, 1_000_000];

// A ten-million-path entry belongs in the sweep conceptually but not in the
// default run: at that size a single sample takes long enough that criterion's
// default sample count turns one benchmark into several minutes, and the whole
// sweep stops being something you run between edits. Add it back deliberately,
// and consider lowering `sample_size` on the group when you do:
//
// const SLOW_PATH_COUNT: u32 = 10_000_000;

fn path_count_sweep(criterion: &mut Criterion) {
    let Ok((option, market)) = build_scenario() else {
        eprintln!("the benchmark scenario is outside the domain; nothing to measure");
        return;
    };

    let mut group = criterion.benchmark_group("monte_carlo_path_counts");
    for path_count in PATH_COUNTS {
        let Ok(paths) = usize::try_from(path_count) else {
            eprintln!("path count {path_count} does not fit this platform's usize; skipped");
            continue;
        };
        let Ok(config) = SimulationConfig::new(SEED, paths, STEPS) else {
            eprintln!("path count {path_count} is not a valid simulation config; skipped");
            continue;
        };

        group.throughput(Throughput::Elements(u64::from(path_count)));

        group.bench_with_input(
            BenchmarkId::new("sequential", path_count),
            &config,
            |bencher, config| {
                bencher.iter(|| {
                    black_box(cpu::price_sequential(
                        black_box(&option),
                        black_box(&market),
                        black_box(config),
                    ))
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("parallel", path_count),
            &config,
            |bencher, config| {
                bencher.iter(|| {
                    black_box(cpu::price_parallel(
                        black_box(&option),
                        black_box(&market),
                        black_box(config),
                    ))
                });
            },
        );
    }
    group.finish();
}

/// The single contract and market every path count is measured against.
///
/// At the money, one year, ordinary volatility: the case where the estimator
/// has the most variance to fight, and therefore the case where a
/// variance-reduction scheme would show up first.
fn build_scenario() -> Result<(EuropeanOption, MarketState), DomainError> {
    let option = EuropeanOption::new(
        OptionKind::Call,
        Dollars::new(100.0)?,
        TimeToExpiry::new(1.0)?,
    )?;
    let market = MarketState::new(
        Dollars::new(100.0)?,
        Volatility::new(0.2)?,
        RiskFreeRate::new(0.03)?,
    )?;
    Ok((option, market))
}

criterion_group!(benches, path_count_sweep);
criterion_main!(benches);
