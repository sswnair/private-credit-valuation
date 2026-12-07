# Formulas and conventions

Every formula the code uses, with its conventions and where it comes from. Rates are decimals unless a column says percent, prices are percent of par, and amounts are US dollars.

## Day counts

| What | Convention | Where |
|---|---|---|
| Curve time | actual days / 365 | `curve.years` |
| Loan interest, discounting and forward rates | actual days / 360, the SOFR market convention | `curve.accrual` |

## Treasury curve

FRED publishes US Treasury yields at constant maturity (Board of Governors, H.15). Bills and notes are quoted differently, so they enter the curve differently.

| Tenor | Quote | Discount factor |
|---|---|---|
| 1, 3 and 6 months | simple rate | DF(t) = 1 / (1 + y t) |
| 1 year | semiannual | DF(1) = (1 + y/2)^-2 |
| 2, 3, 5 and 7 years | par yield, semiannual coupons | bootstrapped |

Par yields are interpolated linearly at every half year from 1.5 to 7 years, starting from the 1-year yield. Each discount factor then comes from the par condition, a note paying c/2 every half year being worth 1:

DF(t_n) = (1 - c/2 * sum of DF(t_i) for i < n) / (1 + c/2)

Zero rates are continuously compounded, z(t) = -ln DF(t) / t, linear in time between the knots and flat beyond the first and last.

The forward rate from t1 to t2, simple and actual/360:

F(t1, t2) = (DF(t1) / DF(t2) - 1) * 360 / days

SOFR swap rates would be the right curve for SOFR loans but are not free. The Treasury curve is used instead, with a basis that makes its first month match SOFR on the valuation date:

b = SOFR - F(0, 30 days)

## The loans

BXSL's schedule of investments gives each position's reference rate, spread, floor (in a footnote), maturity, par, cost and fair value. The code keeps first lien debt on SOFR in US dollars with par and fair value above zero, and merges positions with the same issuer, maturity, spread and floor into one loan:

price = 100 * sum of fair value / sum of par

The schedule does not give payment dates, amortization or call protection. Every loan here pays interest on calendar quarter ends and all its principal at maturity. Interest paid in kind is treated as paid in cash.

## Coupons

coupon = (max(index, floor) + spread) * days / 360, per unit of par

| Period | Index |
|---|---|
| Still to come | F + b for the period |
| Running on the valuation date | the 90-day average SOFR for the days gone and F + b for the days left, weighted by days |

The 90-day average SOFR stands in for SOFR compounded in arrears over the quarter.

## Yield method

Each cash flow is discounted period by period at the projected index plus the discount margin (DM), from the valuation date:

DF_k = DF_(k-1) / (1 + (F_k + b + DM) * tau_k),   tau_k = days from max(start, valuation date) to the period end / 360

value = sum of (coupon_k + principal_k) * DF_k

clean price = 100 * (value - accrued interest)

BXSL reports fair value without accrued interest, so prices are clean. With DM equal to the spread and the floor out of play, a loan is worth exactly par on a payment date: each coupon is what the discounting takes off.

## Calibration

DM0 is the discount margin at which the clean price equals BXSL's mark on the schedule date. The price falls as the DM rises, so DM0 is found by bisection between -5% and 300%, 60 halvings.

The calibrated yield is the single discount rate y that gives the same price:

DF_k = DF_(k-1) / (1 + y * tau_k)

It is the figure BXSL reports as the discount rate for loans valued by yield analysis, in its Level 3 inputs table.

## Re-marking

DM_t = DM0 + beta * (S_t - S_0)

S is the option-adjusted spread of the ICE BofA single-B US High Yield Index (or the BB, CCC and lower, or whole index with `--index`). The change in price from the schedule date t0 to day t splits into three steps:

| Step | Price at t with |
|---|---|
| Pull to par | the curve, SOFR and DM0 of t0 |
| Base rates | the curve and SOFR of t, DM0 |
| Spreads | the curve and SOFR of t, DM0 + (S_t - S_0) |

Each line is the change from the step before. The spreads line is priced at full pass-through and scaled by beta for any other share; over a quarter the DM moves by well under a point, where price is close to linear in the DM.

Spread duration is the price change for a 1 percentage point fall in the DM, from a 1bp move each way.

## Backtest

For each pair of quarter ends no more than 100 days apart, the performing loans at t0 are matched by loan key (issuer, maturity, spread, floor) to BXSL's marks at t1. Loans repaid or amended in between drop out.

actual = price at t1 - price at t0

loan-specific = actual - pull to par - base rates - beta * spreads

beta = sum(w * x * y) / sum(w * x^2),   x = spreads, y = actual - pull to par - base rates

w is each loan's par as a share of its quarter's matched par, so every quarter carries the same total weight. Beta is held between 0 and 1. Each quarter's errors also use a beta fitted on the other quarters only, so they are out of sample. Errors are par-weighted mean absolute differences from BXSL's next marks, in points.

## Live re-mark

The latest quarter's performing loans are re-marked every business day from the quarter end to the last day on which every FRED series has published, at full pass-through and at the fitted beta. Loans on non-accrual, and loans due within 92 days, are held at their marks.

change in value = sum of par * (price at t - price at t0) / 100

per share = change in value / (net assets / NAV per share), both from the latest filing

## Sources

- Blackstone Secured Lending Fund, Forms 10-Q and 10-K, schedules of investments and fair value notes, SEC EDGAR.
- US Treasury yields at constant maturity (Board of Governors, H.15), SOFR and 90-day average SOFR (Federal Reserve Bank of New York), and the ICE BofA US High Yield Index option-adjusted spreads (ICE Data Indices), all from FRED.
- FASB ASC 820, Fair Value Measurement: the yield method and calibration to the transaction or last mark.
