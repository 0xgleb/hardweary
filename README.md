# hardweary

A personal learning environment for numerical finance and GPU programming in
Rust.

The crate models a small slice of derivatives pricing -- European options, a
market state, a portfolio -- and prices it three ways: a closed-form analytic
model on the CPU, a Monte Carlo estimator on the CPU (sequential and
rayon-parallel), and a Monte Carlo estimator on the GPU through CubeCL. Having
the same quantity computed by three independent routes is the whole point: each
one is a check on the others, and a disagreement is information.

## The financial algorithms are deliberately missing

Every function that embodies a financial or numerical algorithm is a `todo!()`
carrying a doc comment that says what belongs there. That is the design, not an
oversight. **The algorithms are the exercise and they are the owner's to write.**

What is already here, because it is plumbing rather than exercise:

- the domain newtypes and their validation, including `domain::Dollars` -- the
  single cash unit that spot prices, strikes, premiums and payoffs all share,
  with the infallible arithmetic the pricing code is written in. Every one of
  them names a unit and nothing else: `Rate` is a continuously compounded
  annual fraction, `Years` is a span of time, and the role a value plays is
  carried by the field or argument name -- `market.risk_free()`,
  `option.until_expiry()`
- the tolerance vocabulary in `testing::tolerance`
- the proptest generators in `testing::strategies`
- the CubeCL smoke-test kernel in `compute::smoke_test`, which adds two slices
  element-wise and contains no finance at all
- the whole test, benchmark and fixture harness described below

The tests for the missing pieces are already written. They are marked
`#[ignore]` with a reason naming what has to exist first, so the suite is green
today and the next task is always visible in the ignore list. Removing an
`#[ignore]` is part of implementing the thing it names.

The benchmarks are also already written, and they **panic** when run, because
the functions they measure are `todo!()`. That is intended: they are real
measurement targets waiting for an implementation, and each bench file says so
in its header.

## Installation

Everything comes from the Nix flake. There is no `cargo install`, no
`brew install`, and no toolchain to manage by hand.

```sh
direnv allow
```

That activates the dev shell: the stable Rust toolchain, `cargo-nextest`, the
GitButler CLI, and the system dependencies. If a tool is missing, add it to the
flake rather than installing it locally.

Without direnv, `nix develop` gets you the same shell.

## Commands

### Tests

```sh
# Fast: the deterministic tests that pass today. Run this constantly.
cargo nextest run

# Everything, including the heavy work. Run this before opening a PR.
cargo nextest run --profile full --run-ignored all

# The accelerated path. Needs a GPU and a backend feature.
cargo nextest run --profile gpu --features gpu --run-ignored all

# Flakiness hunting: retries on, so a test that only passes sometimes shows up.
cargo nextest run --profile stress --run-ignored all

# Property tests on their own, with a deeper search than the default 256 cases.
PROPTEST_CASES=4096 cargo nextest run -E 'binary(properties)'

# Doctests. nextest cannot run these -- rustdoc owns that harness -- so this is
# a separate command and CI has to run it separately too.
cargo test --doc
```

The profiles live in `.config/nextest.toml`; each one has a comment saying what
question it answers.

### Benchmarks

```sh
# All benchmarks. Panics today, on the first todo!() it reaches.
cargo bench

# One file at a time.
cargo bench --bench black_scholes
cargo bench --bench monte_carlo
cargo bench --features gpu --bench gpu

# Record the current numbers under a name.
cargo bench -- --save-baseline before

# ... make a change, then compare against what was recorded.
cargo bench -- --baseline before
```

Save a baseline before starting an optimisation and compare against it
afterwards. Criterion's own run-to-run comparison only remembers the previous
run, which is gone as soon as you run anything twice; a named baseline survives.

Compare like with like: a baseline recorded with one throughput unit, or one
path count, or one feature set, is not comparable with a run using another.

### Formatting and linting

```sh
cargo fmt
cargo clippy --all-targets -- -D clippy::all
```

The crate denies clippy's `pedantic` and `nursery` groups and builds with
`-D warnings`, so a warning is a build failure. `unwrap`, `expect`, `panic!`,
`unreachable!` and panicking indexing are denied outside tests; `clippy.toml`
allows them inside a test function, which is why the test files use them freely
and the helper functions beside them do not.

CI runs the same checks through Nix:

```sh
nix build .#checks.x86_64-linux.cargo-test
nix build .#checks.x86_64-linux.cargo-clippy
nix build .#checks.x86_64-linux.git-hooks
```

## The four kinds of test

They ask different questions and they need different notions of "close enough".
`docs/testing.md` has the full version; this is the shape of it.

**Deterministic** tests have one right answer and assert it exactly. The domain
constructors, the tolerance vocabulary, the sequential-versus-parallel
comparison. No tolerance, or `Tolerance::Exact`. If one of these fails
intermittently, something is genuinely non-deterministic and that is the bug.

**Numerical** tests are deterministic in principle but subject to floating point
error, so they assert within an absolute or relative budget. The analytic price
at an edge case, the finiteness sweep, the convergence check.
`Tolerance::Absolute` near zero, `Tolerance::Relative` at large magnitudes.

**Statistical** tests are about a random quantity and cannot be asserted
exactly, because a large deviation is improbable rather than impossible. They
use a fixed seed plus a tolerance derived from the sample size --
`Tolerance::Statistical` -- so the assertion says "within four standard errors"
rather than "below whichever epsilon someone typed". A hand-picked epsilon on a
stochastic quantity is a statement about the sample size wearing a correctness
costume.

**Differential** tests compare two implementations of the same thing. The
comparison is exact only between the two CPU routes, which are defined to
compute the same sum from the same seed. Everywhere else it is statistical, and
between CPU and GPU it is statistical *and* cross-precision.

## CubeCL constraints that shape everything

**The GPU is f32 and the CPU is f64.** CubeCL's Metal path registers only `f16`,
`bf16` and `f32`, and WGSL has no 64-bit float at all, so there is no `f64` on
Apple Silicon GPUs. `f64` exists on the CPU runtime and on Vulkan devices that
advertise `shaderFloat64`, neither of which is the common case here.

Every CPU/GPU comparison is therefore a cross-precision comparison and needs a
tolerance budget wide enough to absorb roughly seven significant decimal digits,
plus the algorithm's own error. Accumulating a million payoffs in `f32` loses
precision to cancellation long before the statistical error becomes the binding
constraint, so keeping that loss bounded is part of the reduction's job, not an
afterthought.

**CubeCL ships no in-kernel random number generator.** The separate
`cubek-random` crate is not usable here: it is `f32`-only and its stream depends
on launch geometry, so the same seed produces different numbers when the cube
count changes. Reproducibility across backends is a hard requirement of this
crate, so that dependency is deliberately absent.

What goes in its place is a counter-based generator -- Philox or Threefry in
shape -- written as a `#[cube]` function whose output is a pure function of the
seed, the global index and a counter. No state, no sequence, no dependence on
`CUBE_POS` or `CUBE_DIM` or on which thread ran first. That purity is what makes
path number `n` identical whether the sequential CPU loop, a rayon worker or a
GPU thread computed it, which in turn is what makes the three backends
comparable at all.

`metal` and `vulkan` are mutually exclusive in cubecl-wgpu; enabling both is a
build error. Pick one per target.

## Repository layout

| Path                  | Contents                                                |
| --------------------- | ------------------------------------------------------- |
| `src/domain/`         | Validated scalars, contracts, market state, portfolio    |
| `src/models/`         | The analytic model and the Monte Carlo estimator         |
| `src/compute/`        | CPU and GPU execution, plus the CubeCL smoke test        |
| `src/statistics.rs`   | Sample moments and standard error                        |
| `src/testing/`        | Tolerance vocabulary and proptest generators             |
| `tests/`              | Integration tests, one crate per file                    |
| `benches/`            | Criterion benchmarks                                     |
| `fixtures/`           | Golden reference cases from independent sources          |
| `docs/testing.md`     | Where a new test belongs, and why                        |
| `.config/nextest.toml`| Test profiles                                            |

## Your first implementation tasks

In order. Each one ends with un-`#[ignore]`ing the tests that name it -- that is
part of the task, not a follow-up.

1. **Implement the European call and put payoff.** `EuropeanOption::payoff`.
   Everything else depends on it: it is what every Monte Carlo path is averaged
   over and what every price must converge to at expiry. Un-ignore the payoff
   tests in `tests/gpu_cpu_contract.rs`.

2. **Implement analytical Black-Scholes.** `models::black_scholes::price`, and
   `domain::discount_factor` along the way. Add a golden reference case to
   `fixtures/` from an independent source before you trust it -- the property
   tests cannot catch a model that is consistently wrong. Un-ignore the price
   tests in `tests/numerical.rs`.

3. **Make the existing properties pass.** `tests/properties.rs` holds eight
   invariants: non-negativity, the spot bound, monotonicity in spot and in
   volatility, the identity at expiry, and put-call parity. Un-ignore them one
   at a time; each failure tells you something specific about the formula.

4. **Implement sequential CPU Monte Carlo.** `compute::cpu::price_sequential`,
   plus `statistics::moments` and `statistics::standard_error`. Prefer clarity
   over speed: this function is the definition the other two backends have to
   reproduce. Un-ignore the workflow test in `tests/integration.rs`.

5. **Compare Monte Carlo convergence against Black-Scholes.** Un-ignore
   `monte_carlo_error_shrinks_as_paths_increase` in `tests/numerical.rs` and
   `monte_carlo_standard_error_falls_as_one_over_root_paths` in
   `tests/statistical.rs`. If the error does not fall as one over the square
   root of the path count, the paths are correlated -- that is the real lesson
   of this step.

6. **Implement the parallel CPU version.** `compute::cpu::price_parallel`. The
   speedup is the easy part; the constraint is that it must equal the sequential
   result bit for bit, which rules out a shared generator and rules out a
   reduction whose tree shape depends on how rayon split the work. Un-ignore
   `sequential_and_parallel_agree_bit_for_bit` in `tests/differential.rs`.

7. **Implement the CubeCL GPU kernel.** `compute::gpu::price_european`, starting
   from the counter-based generator described above. Run
   `the_gpu_round_trip_adds_two_slices_element_wise` in `tests/integration.rs`
   first to prove the toolchain works before any finance is involved.

8. **Make the CPU/GPU differential tests pass.** `tests/gpu_cpu_contract.rs`
   first, in its written order -- fixed paths, then zero volatility, then the
   generator -- because each stage narrows where a failure can be. Then
   `tests/differential.rs`.

9. **Benchmark all three.** `cargo bench` stops panicking once the three
   backends exist. Save a baseline, then find the path count below which the GPU
   loses to the CPU on launch overhead alone; that crossover is the most
   interesting number the whole exercise produces.
