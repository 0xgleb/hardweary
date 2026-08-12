# European option reference cases

Golden values for the analytic model. Read `README.md` in this directory before
adding a row: **expected values must come from an independent source, never from
this crate.**

Every cell marked `TBD -- fill from independent source` is deliberately empty.
Filling one in with a number this crate produced would turn the table from a
test into a record of the current behaviour.

## Prices

| Case name             | Spot | Strike | Time to expiry | Volatility | Rate | Kind | Expected price                     | Source                             |
| --------------------- | ---- | ------ | -------------- | ---------- | ---- | ---- | ---------------------------------- | ---------------------------------- |
| `at_the_money_call`   | 100  | 100    | 1.0            | 0.20       | 0.05 | Call | TBD -- fill from independent source | TBD -- cite author, edition, page  |
| `at_the_money_put`    | 100  | 100    | 1.0            | 0.20       | 0.05 | Put  | TBD -- fill from independent source | TBD -- cite author, edition, page  |

## Greeks

| Case name             | Delta                              | Gamma                              | Vega                               | Theta                              | Rho                                | Source                            |
| --------------------- | ---------------------------------- | ---------------------------------- | ---------------------------------- | ---------------------------------- | ---------------------------------- | --------------------------------- |
| `at_the_money_call`   | TBD -- fill from independent source | TBD -- fill from independent source | TBD -- fill from independent source | TBD -- fill from independent source | TBD -- fill from independent source | TBD -- cite author, edition, page |
| `at_the_money_put`    | TBD -- fill from independent source | TBD -- fill from independent source | TBD -- fill from independent source | TBD -- fill from independent source | TBD -- fill from independent source | TBD -- cite author, edition, page |

## Conventions

These have to be pinned down before a number means anything, because two sources
that disagree usually disagree about one of these rather than about the
mathematics.

- **Time to expiry** is in years, as a fraction. No day-count convention is
  applied; the number in the table is the number the model receives.
- **Volatility** is annualised and expressed as a fraction, so `0.20` is twenty
  percent.
- **Rate** is the continuously compounded annual risk-free rate, as a fraction.
  A source quoting a simple or annually compounded rate has to be converted
  before its price can be compared, and the conversion belongs in the source
  column.
- **No dividends.** A source that assumes a dividend yield is not comparable
  without restating it.
- **Vega** is quoted per one unit of volatility (a change of `1.00`, not of
  `0.01`), and **theta** per year rather than per day. Both conventions vary
  between sources and are a common cause of a factor of a hundred or of three
  hundred and sixty-five.
- **Precision**: record how many digits the source is good to, and use a
  tolerance that matches. A value quoted to four decimal places does not support
  an assertion tighter than about `1e-4` relative.

## Limiting cases

These need no external source, because the mathematics forces the answer. They
are the cheapest reference cases available and are worth adding first.

| Case name                | Condition                    | Expected                                     |
| ------------------------ | ---------------------------- | -------------------------------------------- |
| `expiring_call`          | Time to expiry is zero       | Exactly the payoff at the current spot        |
| `expiring_put`           | Time to expiry is zero       | Exactly the payoff at the current spot        |
| `zero_rate_discounting`  | Rate is zero                 | Discount factor is exactly one, at any span   |
| `zero_span_discounting`  | Time to expiry is zero       | Discount factor is exactly one, at any rate   |
| `put_call_parity`        | Any legal call and put pair  | Their difference equals the discounted forward |
