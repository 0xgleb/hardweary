//! Infrastructure the tests are written with, shipped as part of the library.
//!
//! It lives in `src/` rather than `tests/` because the integration tests, the
//! property tests, the unit tests and the benchmarks all need the same
//! comparison vocabulary and the same generators. Nothing here computes
//! anything the crate is about; it only makes claims about those computations
//! expressible.

pub mod strategies;
pub mod tolerance;
