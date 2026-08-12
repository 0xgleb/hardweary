# Testing

Where a new test belongs, and why the categories are drawn the way they are.

The short version: a test's home is decided by **what kind of claim it makes**,
not by which module it touches. A claim that has one right answer, a claim that
is right up to floating point, a claim about a random variable, and a claim that
two implementations agree are four different things and they need four different
tolerances. Filing a test by its subject instead of by its claim is how a suite
ends up with a stochastic assertion hidden behind a tight epsilon.

## Directory map

Integration tests live in `tests/`, one crate per file. They see only the
public API, which is the right constraint: a test that needs a private item is
telling you the item should be public or the test should be a unit test in
`src/`.

| File                        | Claims it makes                                              | Tolerance                    | Runs today |
| --------------------------- | ------------------------------------------------------------ | ---------------------------- | ---------- |
| `unit_domain.rs`            | Smart constructors accept and reject the right values; `Dollars` arithmetic | none, `matches!` on variants | yes        |
| `unit_tolerance.rs`         | The comparison vocabulary itself behaves                      | none                         | yes        |
| `properties.rs`             | Invariants over every generated contract and market           | `Absolute`, scaled           | one of nine |
| `numerical.rs`              | Behaviour at the corners of the parameter space               | `Absolute`, `Relative`       | one of six |
| `statistical.rs`            | The generator and the estimator, not the price                | `Statistical`                | none       |
| `differential.rs`           | Two implementations of the same quantity agree                | `Exact` once, `Statistical` otherwise | none |
| `gpu_cpu_contract.rs`       | The GPU reproduces the CPU, stage by stage                    | `Absolute`, cross-precision  | one of six |
| `integration.rs`            | The stages compose into a working pipeline                    | `Statistical`                | none       |

Benchmarks live in `benches/`, one criterion binary per file, declared in
`Cargo.toml` with `harness = false`.

Golden reference cases live in `fixtures/`. See that directory's `README.md`.

## Where a new test goes

Ask what would make it fail.

- **"A wrong input was accepted, or a right one rejected."** `unit_domain.rs`.
  Assert on the specific error variant with `matches!`, never on a rendered
  message -- a reworded message is not a regression.

- **"This is true for every contract and every market."** `properties.rs`, as a
  proptest property over `testing::strategies`. Reach for this before writing
  three examples by hand: an invariant that holds for a quantified input is a
  stronger statement than three points, and proptest shrinks a failure to the
  smallest input that still breaks.

- **"This particular corner is where it goes wrong."** `numerical.rs`. Add a row
  to the `EDGE_CASES` table rather than a new test function; every assertion in
  that file sweeps the table, so one row buys you the whole set of checks.

- **"The randomness or the error bar is wrong."** `statistical.rs`. Not the
  price -- the machinery that produces it.

- **"Two ways of computing this disagree."** `differential.rs` for backend
  comparisons in general, `gpu_cpu_contract.rs` when the point is to isolate
  *which stage* disagrees.

- **"The pieces do not fit together."** `integration.rs`.

If a test would fit in two of these, it is probably making two claims and should
be two tests. A test that fails for several possible reasons tells you only that
something is wrong.

## The four notions of tolerance

`testing::tolerance::Tolerance` has four variants because the suite asks four
genuinely different questions. Picking the wrong one produces a test that is
simultaneously too strict and too loose.

### `Exact`

Bit-for-bit equality. Use it when the two values are *defined* to be the same
arithmetic, not merely to be close.

The case in this crate is `price_sequential` against `price_parallel`. They sum
the same numbers from the same seed; the only difference is which core did which
addition. Any difference at all means the parallel version let scheduling leak
into the random stream or into the reduction order, and that is precisely the
bug the comparison exists to catch. A statistical tolerance there would pass
while the bug shipped.

Do not use it on anything that has been through a transcendental function on two
different code paths, and never on a CPU/GPU comparison.

### `Absolute`

The difference is at most a fixed bound. Use it near zero, where a relative
tolerance degenerates: a payoff that should be zero and comes out at `1e-18`
differs by an infinite fraction and by nothing that matters.

Also use it when the natural budget is derived from something other than the
expected value -- for instance a budget scaled by the spot rather than by a
price that happens to have cancelled to nearly nothing, which is what the
put-call parity property does.

### `Relative`

The difference is at most a fraction of the expected magnitude. Use it at large
magnitudes, where an absolute tolerance degenerates in the other direction: a
price of `1e6` cannot be expected to land within `1e-9` of anything, because
`f64` does not have the digits to spare and `f32` has far fewer.

Watch the degenerate case: when the expected value is zero, `Relative` collapses
to exactness. That is not a bug to work around, it is why `Absolute` exists.

### `Statistical`

The difference is at most `k` standard errors of the estimate. Use it for
anything a random number generator touched.

This is the one that is qualitatively different from the other three. A Monte
Carlo estimate does not converge to the analytic price; it fluctuates around it
with a spread the estimator itself reports. "Is the error below epsilon" has no
correct answer, because a large error is improbable rather than impossible. "Is
the error within four standard errors" does, and choosing the four chooses the
false-failure rate of the test, which is a decision worth making on purpose
rather than by typing a number.

When both sides carry their own error, combine them in quadrature -- `hypot` of
the two -- because the difference of two independent estimators has the sum of
their variances. Using either error alone makes the test too strict by roughly
the square root of two, which is enough to produce failures nobody can explain.

### Cross-precision, which is not a fifth notion

A CPU result is `f64` and a GPU result is `f32`. Comparing them needs the
statistical budget *plus* a relative allowance for the roughly seven significant
decimal digits `f32` carries. Add the two rather than taking the larger: both
sources of error are present at once, and a comparison that ignored either fails
for a reason that is not a bug. The pattern is spelled out in
`tests/differential.rs`.

## Stochastic tests use fixed seeds

**Every test that consumes randomness pins its seed.** No exceptions.

A stochastic test with a random seed fails occasionally by design. A suite with
occasional unexplained failures is a suite people learn to re-run rather than
read, and at that point it has stopped being a test suite. With the seed pinned,
a failure is reproducible on the machine of whoever has to fix it.

The seed alone is not enough, and this is the part that is easy to get wrong. A
fixed seed plus a hand-picked epsilon is *worse* than flaky: it bakes in one
particular sample and will fail the day the generator is legitimately improved,
for a change that made things better. The seed makes the test reproducible; the
sample-size-derived tolerance makes it correct. Both, always.

Concretely:

- Simulation seeds live in a `const SEED` at the top of the file, shared by
  every test in it, so two backends being compared see the same randomness.
- Proptest runs under `rng_seed: RngSeed::Fixed(SEED)` in an explicit
  `ProptestConfig`. `PROPTEST_RNG_SEED` in the environment overrides it, which
  is the deliberate escape hatch for widening the search; if it is set in CI,
  the suite is no longer reproducible.
- Proptest writes a shrunk counterexample to `proptest-regressions/` when a
  property fails. **Commit that file.** It replays the exact input that broke,
  seed or no seed, and it is the only durable record that the bug was ever
  found.

## Benchmarkable code needs a correctness test that is not the benchmark

A benchmark measures how fast something is. It says nothing about whether the
answer is right, and criterion will happily report a beautiful number for a
function that returns a constant. Worse, optimisation is exactly the activity
most likely to break correctness, so the moment a benchmark becomes useful is
the moment its subject stops being trustworthy.

**Rule: nothing gets a benchmark until it has a correctness test that runs
independently of that benchmark.** The correctness test must not import the
benchmark's fixtures or its harness -- if the two share a scenario builder, a
mistake in the scenario makes both wrong in the same direction and neither
notices.

In practice: `benches/black_scholes.rs` has its own `SCENARIOS` table, and
`tests/numerical.rs` has its own `EDGE_CASES` table, deliberately not shared.
The duplication is the point.

## Adding a golden reference case

Property and differential tests cannot catch a model that is consistently,
self-consistently wrong. A price that is always ten percent low satisfies every
monotonicity property and agrees with a Monte Carlo estimator built on the same
mistake. Only an external reference catches that.

1. Read `fixtures/README.md`. The rule there is absolute: **reference values
   come from an independent source or a hand-verifiable calculation, never from
   this crate.**
2. Pick parameters covering a regime the table does not already have.
3. Get the expected values from the source *before* running the code. Knowing
   what the implementation produces makes it very hard to notice that the
   reference disagrees.
4. Add the row to `fixtures/european_reference_cases.md` with every column
   filled in, including the source and how many digits it is good to.
5. Assert with a tolerance that matches the source's precision. A textbook value
   quoted to four decimal places does not support `Tolerance::Relative(1e-12)`.
6. Run the test last. If it fails, suspect your reading of the source before you
   suspect the crate, and check both before changing either.

Limiting cases -- zero volatility, zero time to expiry, zero rate, put-call
parity -- need no external source because the mathematics forces the answer.
They are the cheapest reference cases available and are worth adding first.

## Ignored tests are a work queue

A test marked `#[ignore = "needs X"]` is a specification for X that has already
been written down. The reason string names what has to exist, so
`cargo nextest run --run-ignored all` shows the outstanding work and
`grep -r '#\[ignore' tests/` reads as a to-do list ordered by file.

Two rules keep that useful:

- **Every `#[ignore]` carries a reason naming what is missing.** A bare
  `#[ignore]` is a test nobody will ever switch back on.
- **Never weaken a test to remove its `#[ignore]`.** The test asserts correct
  behaviour; if it fails, the code is wrong. A test edited until it passes is
  worse than no test, because it now certifies the bug.
