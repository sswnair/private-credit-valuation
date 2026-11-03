# Formulas and conventions

Every formula the code uses, with its conventions and where it comes from. Rates are decimals unless a column says percent, prices are percent of the principal outstanding, and amounts are millions of US dollars.

## Day counts

| What | Convention | Where |
|---|---|---|
| Curve time | actual days / 365 | `curve.years` |
| Loan interest and forward rates | actual days / 360, the SOFR market convention | `curve.accrual` |
| IRR | actual days / 365 | `pipeline.xirr` |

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

## Coupons

coupon = principal outstanding * (max(index, floor) + spread) * days / 360

| Coupon | Index |
|---|---|
| Already paid | 90-day average SOFR published on the payment date, standing in for SOFR compounded in arrears over the quarter |
| Still to come | F + b for the period |
| Current, when valuing between payment dates | the 90-day average for the days gone and F + b for the days left, weighted by days |

Payments fall on calendar quarter ends and at maturity. Amortization is `amort_pct` of the original principal a year, in four equal parts on each quarter end before maturity, with the rest due at maturity.

## Yield method

Discount factors are built period by period at the projected index plus the discount margin (DM), the usual discount margin convention for floating rate notes:

DF_k = DF_k-1 / (1 + (F_k + b + DM) * tau_k)

The first period runs from the valuation date. With the floor out of play, a loan valued on a payment date at DM equal to its spread is worth exactly par, which the tests check.

**Price to worst.** The borrower may repay at the call price from each date in `call_schedule`, and does so when that costs it less than keeping the loan. The value is the lowest of:

- holding to maturity
- repaying today, if the loan allows it: the call price
- repaying on each later payment date it allows: the cash flows to that date, with the scheduled amortization at par and the rest of the principal at that date's call price

**Clean price** = (dirty value - accrued interest) / principal outstanding * 100. Quarter-end valuations fall on payment dates, so accrued interest is zero there.

**Floors** are valued at their intrinsic value on the forward curve. This understates them when SOFR is near the floor. SOFR stays far above every floor in this book.

## Calibration and the discount margin over time

At entry, DM0 is solved with Brent's method so that the model gives back the price paid. The transaction is taken as fair value on its date, as ASC 820 and IFRS 13 expect.

After entry:

DM_t = DM0 + beta * [S(score0, t) - S(score0, entry)] + [S(score_t, t) - S(score0, t)]

- S(score, t) is the public high yield spread for a credit score on day t (below).
- The first bracket is the market: how far spreads for a borrower of the entry credit quality have moved since entry. Beta (default 1) is the share passed on.
- The second bracket is the credit: the gap between the spread for the borrower's credit score now and at entry, at today's spreads.

The premium at entry, DM0 - S(score0, entry), is what the loan pays over public bonds of the same implied rating. The method keeps it fixed.

## Credit score and implied rating

leverage = net debt / LTM EBITDA

interest coverage = LTM EBITDA / (net debt * (max(90-day average SOFR, floor) + spread))

Interest uses the loan's own coupon as a stand-in for the borrower's cost of debt.

| Score | Index | Leverage | Coverage |
|---|---|---|---|
| 0 | ICE BofA BB | 3.5x | 3.0x |
| 1 | ICE BofA Single-B | 5.5x | 1.75x |
| 2 | ICE BofA CCC & Lower | 7.5x | 1.1x |

Each metric maps to a score linearly between the anchors and is capped at 0 and 2. The credit score is the average of the two. S(score) interpolates the three index spreads in logs, so a score of 1.5 gets the geometric mean of the single-B and CCC spreads. The implied rating shown in the report is the score in thirds: BB, BB-, B+, B, B-, CCC+, CCC.

## Recovery method

enterprise value = LTM EBITDA * ev_multiple * (1 - 5% sale costs)

EV coverage = (enterprise value - senior_ahead) / (facility * share of principal outstanding)

A loan is impaired when EV coverage is below 1. From then on it is on non-accrual: payments due are missed, the interest is lost and the principal stays outstanding. Its value is

price = 100 * EV coverage * exp(-(SOFR + DM) * 1 year)

the recovery from a sale today, discounted for the year a sale or restructuring takes.

## The bridge

For each loan over each quarter, from t0 (the previous quarter end, or the entry date for a loan bought in the quarter) to t1:

| Line | Revalue at t1 with | Equals |
|---|---|---|
| Pull to par | t0's yields by tenor, SOFR, index spreads and DM | V_A + principal paid - V0 |
| Base rates | t1's yields and SOFR | V_B - V_A |
| Market spreads | t1's index spreads at the t0 credit score | V_C - V_B |
| Credit | the t1 credit score | V_D - V_C |
| Impairment | the recovery method, if the loan is impaired at t1 | V1 - V_D |
| Income | | interest paid in the quarter |
| Repayments | for a loan repaid in the quarter | proceeds - V0 |

V0 is the value at t0, or the price paid. The lines add up to V1 + interest + principal - V0, which the tests check. While a loan stays impaired, any change in its recovery value is credit. A loan that leaves the recovery method puts its whole change in impairment.

## Fund returns

Modified Dietz by quarter, on the loans held in the quarter:

R = (V1 - V0 - F) / (V0 + sum of w_i F_i)

F_i are flows into the book (purchases positive; interest, principal and repayments negative) and w_i the share of the quarter left after each. Quarterly returns are linked by multiplying (1 + R). The IRR solves sum of CF_i / (1 + r)^(days_i / 365) = 0 over every purchase, payment and the final fair value.

Income yield = a year of interest at each quarter end's coupons on the loans that are paying / fair value of the book.

Volatility = standard deviation of quarterly returns after the first quarter * 2, to annualize.

## Widest-spread days

For each quarter, the day the ICE BofA US High Yield Index spread was widest. Loans held for the whole quarter are revalued on that day with its market data, the discount margin moved with the market, and the borrower figures known at the start of the quarter. The change is measured against their values at the start of the quarter, as is the change to the quarter end.

## Level 3 disclosure and sensitivity

As in the fair value notes of a fund's financial statements: for the yield method, the discount rate (SOFR plus DM) as a range and a fair value weighted average; for the recovery method, the EBITDA multiple. Sensitivities move every discount margin by 50 basis points, and every recovery multiple by half a turn.

## Sources

- ICE BofA BB US High Yield Index (BAMLH0A1HYBB), Single-B (BAMLH0A2HYB), CCC & Lower (BAMLH0A3HYC) and US High Yield Index (BAMLH0A0HYM2) option-adjusted spreads, ICE Data Indices, LLC, retrieved from FRED, Federal Reserve Bank of St. Louis.
- Secured Overnight Financing Rate (SOFR) and 90-day average SOFR (SOFR90DAYAVG), Federal Reserve Bank of New York, retrieved from FRED.
- Market yield on US Treasury securities at constant maturity, 1 month to 7 years (DGS1MO to DGS7), Board of Governors of the Federal Reserve System, retrieved from FRED.
- FASB ASC 820 and IFRS 13, Fair Value Measurement.
