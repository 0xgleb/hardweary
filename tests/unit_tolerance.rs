//! Unit tests for the comparison vocabulary the rest of the suite is written
//! with.
//!
//! `Tolerance` is fully implemented, so every test here must pass today and
//! none of them is `#[ignore]`d. These tests matter more than their size
//! suggests: every numerical assertion in the crate delegates its notion of
//! "close enough" to this type, so a bug here makes the whole suite either
//! blind or flaky, and it makes it so silently.

use hardweary::testing::tolerance::Tolerance;

/// One of each variant, for the tests that assert something true of all of
/// them.
const EVERY_VARIANT: [Tolerance; 4] = [
    Tolerance::Exact,
    Tolerance::Absolute(1.0),
    Tolerance::Relative(0.5),
    Tolerance::Statistical {
        standard_error: 1.0,
        sigmas: 4.0,
    },
];

#[test]
fn exact_matches_identical_values() {
    assert!(Tolerance::Exact.matches(1.25, 1.25));
    assert!(Tolerance::Exact.matches(0.0, 0.0));
}

/// The smallest representable difference is still a difference. This is the
/// property that makes `Exact` able to catch a parallel reduction that
/// reordered its additions.
#[test]
fn exact_rejects_the_smallest_representable_difference() {
    assert!(!Tolerance::Exact.matches(1.0, 1.0 + f64::EPSILON));
}

/// Infinity is a legitimate value to compare exactly, unlike NaN: two infinite
/// results agreeing is information, whereas two NaNs agreeing is not.
#[test]
fn exact_matches_infinity_against_itself() {
    assert!(Tolerance::Exact.matches(f64::INFINITY, f64::INFINITY));
    assert!(!Tolerance::Exact.matches(f64::INFINITY, f64::NEG_INFINITY));
}

#[test]
fn absolute_matches_inside_its_bound_and_rejects_outside() {
    let tolerance = Tolerance::Absolute(0.01);
    assert!(tolerance.matches(1.005, 1.0));
    assert!(tolerance.matches(0.995, 1.0));
    assert!(!tolerance.matches(1.011, 1.0));
}

/// The bound is inclusive: a difference exactly equal to the budget passes.
#[test]
fn absolute_matches_a_difference_equal_to_its_bound() {
    assert!(Tolerance::Absolute(0.25).matches(1.25, 1.0));
}

/// The case `Absolute` exists for. A payoff that should be zero and comes out
/// at 1e-18 is off by an infinite fraction and by nothing that matters.
#[test]
fn absolute_matches_near_zero_where_relative_would_not() {
    let tiny = 1e-18;
    assert!(Tolerance::Absolute(1e-12).matches(tiny, 0.0));
    assert!(!Tolerance::Relative(0.5).matches(tiny, 0.0));
}

#[test]
fn relative_matches_a_proportional_difference() {
    let tolerance = Tolerance::Relative(0.01);
    assert!(tolerance.matches(1_000_500.0, 1_000_000.0));
    assert!(!tolerance.matches(1_020_000.0, 1_000_000.0));
}

/// The fraction is taken against the expected magnitude, so a negative expected
/// value gets the same budget as its positive mirror.
#[test]
fn relative_uses_the_magnitude_of_the_expected_value() {
    assert!(Tolerance::Relative(0.1).matches(-99.0, -100.0));
}

/// With an expected value of zero the allowed difference is zero times
/// anything, which is zero -- so `Relative` collapses to exactness. This is not
/// a bug to be papered over; it is why `Absolute` exists.
#[test]
fn relative_degenerates_to_exactness_when_the_expected_value_is_zero() {
    assert!(Tolerance::Relative(0.5).matches(0.0, 0.0));
    assert!(!Tolerance::Relative(0.5).matches(1e-300, 0.0));
}

#[test]
fn statistical_matches_inside_its_sigma_budget_and_rejects_outside() {
    let tolerance = Tolerance::Statistical {
        standard_error: 0.5,
        sigmas: 4.0,
    };
    assert!(tolerance.matches(101.9, 100.0));
    assert!(!tolerance.matches(102.1, 100.0));
}

/// An estimator that claims zero uncertainty is claiming an exact answer, and
/// the tolerance holds it to that claim.
#[test]
fn statistical_with_zero_standard_error_demands_exactness() {
    let tolerance = Tolerance::Statistical {
        standard_error: 0.0,
        sigmas: 4.0,
    };
    assert!(tolerance.matches(100.0, 100.0));
    assert!(!tolerance.matches(100.000_001, 100.0));
}

/// A NaN is always a bug in the code under test. A comparison that accepted one
/// would hide exactly the failure it was written to detect.
#[test]
fn nan_never_matches_under_any_variant() {
    for tolerance in EVERY_VARIANT {
        assert!(
            !tolerance.matches(f64::NAN, 1.0),
            "{tolerance:?} accepted a NaN actual value"
        );
        assert!(
            !tolerance.matches(1.0, f64::NAN),
            "{tolerance:?} accepted a NaN expected value"
        );
        assert!(
            !tolerance.matches(f64::NAN, f64::NAN),
            "{tolerance:?} matched NaN against itself"
        );
    }
}

/// A nonsensical budget matches nothing rather than being quietly reinterpreted
/// as its absolute value. Silently fixing up the caller's mistake would turn a
/// typed sign error into a test that passes for the wrong reason.
#[test]
fn negative_budgets_match_nothing() {
    let nonsensical = [
        Tolerance::Absolute(-1.0),
        Tolerance::Relative(-0.1),
        Tolerance::Statistical {
            standard_error: -1.0,
            sigmas: 4.0,
        },
        Tolerance::Statistical {
            standard_error: 1.0,
            sigmas: -4.0,
        },
    ];
    for tolerance in nonsensical {
        assert!(
            !tolerance.matches(1.0, 1.0),
            "{tolerance:?} matched despite a negative budget"
        );
    }
}

/// A failure message has to report the budget that was blown, not only the two
/// numbers -- otherwise the reader has to go and find the tolerance themselves
/// before they can tell whether the miss was by a hair or by a mile.
#[test]
fn describe_mismatch_reports_both_values_and_the_difference() {
    let description = Tolerance::Absolute(0.01).describe_mismatch(1.5, 1.0);
    assert!(
        description.contains("1.5") && description.contains('1'),
        "the description omitted one of the values: {description}"
    );
    assert!(
        description.contains("0.5"),
        "the description omitted the difference: {description}"
    );
}
