//! CPU execution of the Monte Carlo estimator, sequentially and in parallel.
//!
//! Both routines here are `f64`. They are the reference the GPU path is judged
//! against, so their agreement with each other has to be exact rather than
//! approximate -- see [`price_parallel`].

use crate::domain::{EuropeanOption, MarketState};
use crate::models::{MonteCarloEstimate, SimulationConfig};

/// The Monte Carlo price computed on one thread.
///
/// TO IMPLEMENT: the straightforward loop -- generate each path's terminal
/// spot from the stream fixed by `config.seed()`, take its payoff, accumulate
/// the mean and the variance of the sample, discount, and return both the
/// price and the standard error.
///
/// This is the definition of what the other two backends have to reproduce, so
/// prefer clarity over speed here. If it is ever ambiguous what the parallel
/// or GPU version "should" have produced, this function is the answer.
pub fn price_sequential(
    option: &EuropeanOption,
    market: &MarketState,
    config: &SimulationConfig,
) -> MonteCarloEstimate {
    todo!("price {option:?} under {market:?} on one thread with {config:?}")
}

/// The Monte Carlo price computed across rayon's thread pool.
///
/// TO IMPLEMENT: the same estimate as [`price_sequential`], using rayon to
/// spread the paths over cores.
///
/// The hard constraint is that for a given [`SimulationConfig`] this must
/// return exactly the same numbers as [`price_sequential`], down to the last
/// bit -- not "close enough". That rules out two tempting shortcuts. A
/// generator advanced by whichever worker gets there first makes the stream
/// depend on scheduling, so each path's randomness has to be a pure function
/// of its own index. Floating point addition is not associative, so a
/// reduction whose tree shape depends on how rayon split the work will drift
/// from the sequential sum; the accumulation order has to be fixed by the data
/// rather than by the thread pool.
///
/// Those two constraints are the actual lesson of this function. The speedup
/// is the easy part.
pub fn price_parallel(
    option: &EuropeanOption,
    market: &MarketState,
    config: &SimulationConfig,
) -> MonteCarloEstimate {
    todo!("price {option:?} under {market:?} across rayon workers with {config:?}")
}
