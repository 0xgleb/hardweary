//! The CPU/GPU contract, tested one stage at a time.
//!
//! # Why the input paths are checked in rather than simulated
//!
//! A CPU/GPU comparison that starts from each side's own random numbers cannot
//! localise a failure. If the two prices disagree, the cause is the randomness,
//! the payoff, the reduction or the precision, and the test says nothing about
//! which. Worse, the failures can cancel: a payoff bug and a generator bug can
//! produce two wrong prices that happen to agree, and the test passes.
//!
//! So the financial kernel is tested against **fixed input paths**.
//! [`TERMINAL_SPOTS`] is a hand-written array of terminal underlying prices,
//! checked into this file, fed unchanged through both the CPU payoff and
//! reduction and the GPU ones. With the randomness removed from the comparison,
//! a disagreement can only come from the payoff, the reduction or the precision
//! -- which is a finding rather than a mystery.
//!
//! The simulation stage is then tested separately, further down, where a
//! disagreement can only come from the randomness. Two narrow tests that each
//! point at one subsystem beat one broad test that points at four.
//!
//! # CPU is f64, GPU is f32
//!
//! Every comparison in this file is cross-precision, for the reasons set out in
//! the module docs of `compute::gpu`. Nothing here asserts equality between a
//! CPU number and a GPU number.

use hardweary::domain::{Dollars, DomainError, EuropeanOption, OptionKind, TimeToExpiry};
use hardweary::statistics::moments;
use hardweary::testing::tolerance::Tolerance;

#[cfg(feature = "gpu")]
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
#[cfg(feature = "gpu")]
use hardweary::compute::{cpu, gpu};
#[cfg(feature = "gpu")]
use hardweary::domain::{MarketState, RiskFreeRate, Volatility};
#[cfg(feature = "gpu")]
use hardweary::models::SimulationConfig;

/// The fixed terminal underlying prices both sides consume.
///
/// Hand-written rather than generated, and deliberately spread across the
/// strike: some expire worthless, some expire barely in the money, one is far
/// enough in that it dominates the average. A fixture where every path landed on
/// the same side of the strike would pass with a payoff that ignored the strike
/// entirely.
///
/// Every value is a multiple of a quarter and well under two million, so every
/// one is exactly representable in `f32`. That is deliberate: a fixture that
/// rounded on the way to the device would make the tolerance measure the fixture
/// instead of the kernel.
///
/// A `static` rather than a `const` so a slice of it can be handed to both sides
/// without going through a temporary.
static TERMINAL_SPOTS: [f64; 16] = [
    60.0, 72.5, 84.25, 91.0, 96.5, 99.0, 99.75, 100.0, 100.25, 101.5, 108.0, 115.75, 124.0, 140.5,
    177.25, 240.0,
];

/// The strike the fixed paths are measured against. Chosen to sit inside the
/// spread of [`TERMINAL_SPOTS`] so both branches of the payoff are exercised.
const FIXTURE_STRIKE: f64 = 100.0;

/// The contract kind the payoff tests use.
const FIXTURE_KIND: OptionKind = OptionKind::Call;

/// The largest magnitude at which a multiple of a quarter is still exact in
/// `f32`: the mantissa is 24 bits, and two of them go to the fractional part.
const LARGEST_EXACT_QUARTER_MULTIPLE: f64 = 4_194_304.0;

#[cfg(feature = "gpu")]
const SEED: u64 = 20_240_101;
#[cfg(feature = "gpu")]
const STEPS: usize = 1;
#[cfg(feature = "gpu")]
const PATHS: usize = 100_000;

/// The relative budget a `f32` result gets against a `f64` reference, standing
/// in for the roughly seven significant decimal digits `f32` carries.
#[cfg(feature = "gpu")]
const CROSS_PRECISION_RELATIVE_BUDGET: f64 = 1e-5;

/// How many combined standard errors of disagreement the stochastic comparison
/// allows.
#[cfg(feature = "gpu")]
const SIGMAS: f64 = 4.0;

/// The one test here that runs today: the fixture itself is sound.
///
/// Every entry has to be a legal spot, the array has to straddle the strike, and
/// every value has to be exactly representable in `f32`. That last property is
/// what lets a CPU/GPU difference be attributed to the kernel rather than to the
/// inputs.
#[test]
fn the_fixed_terminal_spots_are_a_sound_fixture() {
    for spot in TERMINAL_SPOTS {
        let settled = Dollars::new(spot).expect("every fixture value is finite");
        assert!(
            settled > Dollars::ZERO,
            "the fixture contains {spot}, which is not a legal underlying price"
        );
        assert!(
            is_exactly_representable_in_f32(spot),
            "the fixture value {spot} is not exact in f32 and would bias the comparison"
        );
    }

    assert!(
        TERMINAL_SPOTS.iter().any(|spot| *spot < FIXTURE_STRIKE),
        "no fixture path expires worthless, so the zero branch of the payoff is untested"
    );
    assert!(
        TERMINAL_SPOTS.iter().any(|spot| *spot > FIXTURE_STRIKE),
        "no fixture path expires in the money, so the exercised branch is untested"
    );
}

/// The payoff branch: a call that settles below its strike is worthless.
///
/// This asserts a property of the contract rather than a formula, so it stays
/// true whatever form the implementation takes.
#[test]
#[ignore = "needs EuropeanOption::payoff"]
fn the_cpu_payoff_is_zero_for_every_path_that_expires_worthless() {
    let option = build_option().expect("the fixture contract is legal");
    for spot in TERMINAL_SPOTS {
        if spot >= FIXTURE_STRIKE {
            continue;
        }
        let settled = Dollars::new(spot).expect("the fixture is sound");
        let payoff = option.payoff(settled);
        assert!(
            Tolerance::Exact.matches(payoff.get(), 0.0),
            "a call settling at {spot} below a strike of {FIXTURE_STRIKE} paid {payoff:?}"
        );
    }
}

/// The reduction stage on the CPU, over the fixed paths.
///
/// Reducing a known sample is where an off-by-one in the count, or a
/// population-versus-sample choice of variance, shows up. Neither is visible in
/// a price.
#[test]
#[ignore = "needs EuropeanOption::payoff and statistics::moments"]
fn the_cpu_reduction_of_the_fixed_paths_is_well_formed() {
    let payoffs = cpu_payoffs().expect("the fixture is sound");
    let reduced = moments(&payoffs).expect("a non-empty sample has moments");

    assert!(
        reduced.mean() > 0.0,
        "a call over paths that straddle the strike cannot be worthless"
    );
    assert!(reduced.variance() >= 0.0, "a variance cannot be negative");
    assert!(
        reduced.mean().is_finite() && reduced.variance().is_finite(),
        "the reduction produced a non-finite moment"
    );
}

/// The financial kernel, with the randomness taken out of the picture.
///
/// Both sides see the same terminal spots, so a disagreement is a payoff bug, a
/// reduction bug, or the `f32` precision -- and the budget accounts for the last
/// of those, which leaves the first two.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a GPU payoff kernel in compute::gpu, and a GPU"]
fn gpu_payoff_matches_cpu_for_fixed_paths() {
    let option = build_option().expect("the fixture contract is legal");
    let device = WgpuDevice::default();

    let host = cpu_payoffs().expect("the fixture is sound");
    let accelerated = gpu_payoffs(&device, &option, &TERMINAL_SPOTS);

    assert_eq!(
        host.len(),
        accelerated.len(),
        "the two backends returned different path counts"
    );
    for (index, (host_payoff, device_payoff)) in host.iter().zip(accelerated.iter()).enumerate() {
        let tolerance = Tolerance::Absolute(CROSS_PRECISION_RELATIVE_BUDGET * host_payoff.abs());
        assert_within_labelled(tolerance, *device_payoff, *host_payoff, index);
    }
}

/// The simulation stage, tested separately from the kernel above.
///
/// A degenerate zero-volatility market removes the randomness from the price
/// without removing the pipeline that produces it, so a disagreement here is
/// about the deterministic evolution and the discounting rather than about the
/// generator. Run this before the stochastic comparison: if it fails, the
/// generator is not the thing to look at.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs compute::gpu::price_european and compute::cpu::price_sequential, and a GPU"]
fn gpu_and_cpu_agree_on_a_zero_volatility_market() {
    let option = build_option().expect("the fixture contract is legal");
    let market = build_market(0.0).expect("zero volatility is legal");
    let config = SimulationConfig::new(SEED, PATHS, STEPS).expect("the config is valid");
    let device = WgpuDevice::default();

    let host = cpu::price_sequential(&option, &market, &config);
    let accelerated = gpu::price_european::<WgpuRuntime>(&device, &option, &market, &config);

    let budget = CROSS_PRECISION_RELATIVE_BUDGET * host.price().get().abs();
    assert_within(
        Tolerance::Absolute(budget),
        accelerated.price().get(),
        host.price().get(),
    );
}

/// The randomness stage, in a market where it is the only thing left that can
/// differ.
///
/// `tests/differential.rs` compares the two prices under an ordinary market;
/// what this adds is the ordering. Once the payoff test and the zero-volatility
/// test both pass, a failure here isolates to the counter-based generator, which
/// is the piece with no CPU equivalent and therefore the piece most likely to be
/// wrong.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs the counter-based GPU generator and compute::gpu::price_european, and a GPU"]
fn gpu_and_cpu_agree_once_only_the_generator_differs() {
    let option = build_option().expect("the fixture contract is legal");
    let market = build_market(0.2).expect("an ordinary volatility is legal");
    let config = SimulationConfig::new(SEED, PATHS, STEPS).expect("the config is valid");
    let device = WgpuDevice::default();

    let host = cpu::price_sequential(&option, &market, &config);
    let accelerated = gpu::price_european::<WgpuRuntime>(&device, &option, &market, &config);

    let statistical = host.standard_error().hypot(accelerated.standard_error()) * SIGMAS;
    let precision = CROSS_PRECISION_RELATIVE_BUDGET * host.price().get().abs();
    assert_within(
        Tolerance::Absolute(statistical + precision),
        accelerated.price().get(),
        host.price().get(),
    );
}

/// The payoff of every fixed path, computed on the CPU in `f64`.
///
/// This is the reference side of the contract: whatever the GPU produces has to
/// reproduce these numbers to within the `f32` budget.
fn cpu_payoffs() -> Result<Vec<f64>, DomainError> {
    let option = build_option()?;
    TERMINAL_SPOTS
        .iter()
        .map(|spot| Dollars::new(*spot).map(|settled| option.payoff(settled).get()))
        .collect()
}

/// The payoff of every fixed path, computed on the GPU in `f32`.
///
/// TO IMPLEMENT IN THE LIBRARY, NOT HERE. `compute::gpu` exposes only
/// `price_european` today, which owns the whole pipeline and therefore cannot be
/// pointed at a fixed set of terminal spots. Add a kernel that takes already
/// simulated terminal spots and returns payoffs, then replace this stub with a
/// call to it. Implementing the payoff in this file instead would make the test
/// compare two copies of the same idea.
#[cfg(feature = "gpu")]
fn gpu_payoffs(device: &WgpuDevice, option: &EuropeanOption, terminal_spots: &[f64]) -> Vec<f64> {
    let _ = device;
    todo!(
        "payoffs of {option:?} over {count} fixed terminal spots on the GPU",
        count = terminal_spots.len()
    )
}

/// The fixture contract.
fn build_option() -> Result<EuropeanOption, DomainError> {
    EuropeanOption::new(
        FIXTURE_KIND,
        Dollars::new(FIXTURE_STRIKE)?,
        TimeToExpiry::new(1.0)?,
    )
}

/// A market at the money for the fixture strike, with the given volatility.
#[cfg(feature = "gpu")]
fn build_market(volatility: f64) -> Result<MarketState, DomainError> {
    MarketState::new(
        Dollars::new(FIXTURE_STRIKE)?,
        Volatility::new(volatility)?,
        RiskFreeRate::new(0.03)?,
    )
}

/// Whether a value is a multiple of a quarter small enough to be exact in
/// `f32`.
///
/// Checked this way rather than by narrowing and widening back, because the
/// narrowing cast is exactly the operation under suspicion: a fixture value that
/// rounds on the way to the device injects its own error into a comparison whose
/// whole purpose is to measure someone else's.
fn is_exactly_representable_in_f32(value: f64) -> bool {
    let quarters = value * 4.0;
    Tolerance::Exact.matches(quarters, quarters.trunc())
        && value.abs() <= LARGEST_EXACT_QUARTER_MULTIPLE
}

/// Asserts `actual` is within `tolerance` of `expected`, reporting the budget
/// that was blown rather than only the two numbers.
#[cfg(feature = "gpu")]
fn assert_within(tolerance: Tolerance, actual: f64, expected: f64) {
    assert!(
        tolerance.matches(actual, expected),
        "{description}",
        description = tolerance.describe_mismatch(actual, expected)
    );
}

/// The same, naming which path disagreed.
#[cfg(feature = "gpu")]
fn assert_within_labelled(tolerance: Tolerance, actual: f64, expected: f64, path: usize) {
    assert!(
        tolerance.matches(actual, expected),
        "path {path}: {description}",
        description = tolerance.describe_mismatch(actual, expected)
    );
}
