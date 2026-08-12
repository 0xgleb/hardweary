//! Proptest strategies that generate valid domain values.
//!
//! Property tests are the bottom of this crate's testing pyramid: the
//! interesting facts about a pricing model are invariants that hold for every
//! contract and every market, not assertions about three hand-picked numbers.
//! These strategies produce the inputs those properties quantify over.
//!
//! Every generator is built from an [`InputRanges`], so the bounds live in one
//! place instead of being scattered through the test suite as literals. A test
//! that needs a different regime -- deep out of the money, very short dated,
//! extreme volatility -- constructs its own [`InputRanges`] rather than
//! reaching for a bespoke generator.

use core::ops::RangeInclusive;

use proptest::prelude::{Just, Strategy, prop_oneof};

use crate::domain::{
    Dollars, EuropeanOption, MarketState, OptionKind, RiskFreeRate, TimeToExpiry, Volatility,
};

/// The bounds every generated value is drawn from.
///
/// The defaults describe an ordinary equity option: prices in the tens to
/// hundreds, volatilities from a few percent to well above anything a calm
/// market shows, rates spanning mildly negative to distinctly high, and
/// expiries from a few days to a few years.
#[derive(Debug, Clone, PartialEq)]
pub struct InputRanges {
    /// The spot prices to draw from.
    pub spot: RangeInclusive<f64>,
    /// The strikes to draw from.
    pub strike: RangeInclusive<f64>,
    /// The volatilities to draw from, as fractions.
    pub volatility: RangeInclusive<f64>,
    /// The risk-free rates to draw from, as fractions.
    pub rate: RangeInclusive<f64>,
    /// The times to expiry to draw from, in years.
    pub time_to_expiry: RangeInclusive<f64>,
}

impl Default for InputRanges {
    fn default() -> Self {
        Self {
            spot: 1.0..=1_000.0,
            strike: 1.0..=1_000.0,
            volatility: 0.01..=2.0,
            rate: -0.05..=0.25,
            time_to_expiry: 0.01..=5.0,
        }
    }
}

/// Spot prices drawn from `ranges`.
///
/// Kept distinct from [`strike`] even though both yield [`Dollars`]. The two
/// are different *roles* with different sensible bounds, and a test that wants
/// a deep out of the money regime moves one of them without touching the other;
/// sharing a unit is not a reason to share a generator.
pub fn spot(ranges: &InputRanges) -> impl Strategy<Value = Dollars> {
    ranges
        .spot
        .clone()
        .prop_filter_map("spot outside its domain", |value| Dollars::new(value).ok())
}

/// Strikes drawn from `ranges`.
pub fn strike(ranges: &InputRanges) -> impl Strategy<Value = Dollars> {
    ranges
        .strike
        .clone()
        .prop_filter_map("strike outside its domain", |value| {
            Dollars::new(value).ok()
        })
}

/// Volatilities drawn from `ranges`.
pub fn volatility(ranges: &InputRanges) -> impl Strategy<Value = Volatility> {
    ranges
        .volatility
        .clone()
        .prop_filter_map("volatility outside its domain", |value| {
            Volatility::new(value).ok()
        })
}

/// Risk-free rates drawn from `ranges`.
pub fn risk_free_rate(ranges: &InputRanges) -> impl Strategy<Value = RiskFreeRate> {
    ranges
        .rate
        .clone()
        .prop_filter_map("risk-free rate outside its domain", |value| {
            RiskFreeRate::new(value).ok()
        })
}

/// Times to expiry drawn from `ranges`.
pub fn time_to_expiry(ranges: &InputRanges) -> impl Strategy<Value = TimeToExpiry> {
    ranges
        .time_to_expiry
        .clone()
        .prop_filter_map("time to expiry outside its domain", |value| {
            TimeToExpiry::new(value).ok()
        })
}

/// Calls and puts, with equal weight.
pub fn option_kind() -> impl Strategy<Value = OptionKind> {
    prop_oneof![Just(OptionKind::Call), Just(OptionKind::Put)]
}

/// European contracts whose strike and expiry are drawn from `ranges`.
///
/// A draw whose strike is not strictly positive is rejected rather than
/// unwrapped, so an [`InputRanges`] that reaches below a legal strike narrows
/// the search instead of failing the run.
pub fn european_option(ranges: &InputRanges) -> impl Strategy<Value = EuropeanOption> {
    (option_kind(), strike(ranges), time_to_expiry(ranges)).prop_filter_map(
        "contract outside its domain",
        |(kind, strike_value, time_to_expiry_value)| {
            EuropeanOption::new(kind, strike_value, time_to_expiry_value).ok()
        },
    )
}

/// Market states whose spot, volatility and rate are drawn from `ranges`.
///
/// A draw whose spot is not strictly positive is rejected on the same terms as
/// in [`european_option`].
pub fn market_state(ranges: &InputRanges) -> impl Strategy<Value = MarketState> {
    (spot(ranges), volatility(ranges), risk_free_rate(ranges)).prop_filter_map(
        "market outside its domain",
        |(spot_value, volatility_value, rate_value)| {
            MarketState::new(spot_value, volatility_value, rate_value).ok()
        },
    )
}

/// A contract paired with a market to price it against.
///
/// The strike and the spot are drawn independently, so the pair covers deep in
/// the money, at the money and deep out of the money without any of those
/// cases having to be enumerated.
pub fn european_option_and_market(
    ranges: &InputRanges,
) -> impl Strategy<Value = (EuropeanOption, MarketState)> {
    (european_option(ranges), market_state(ranges))
}
