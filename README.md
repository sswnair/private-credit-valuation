# Private credit valuation

[![tests](https://github.com/sswnair/private-credit-valuation/actions/workflows/tests.yml/badge.svg)](https://github.com/sswnair/private-credit-valuation/actions/workflows/tests.yml)

Values a book of 12 private credit loans at every quarter end by the yield method, the way a valuation firm marks a direct lending fund, and explains every change in value. The loans are made up. The market data is real: SOFR, US Treasury yields and ICE BofA high yield spreads from FRED.

## What it does

1. Builds a zero curve each day from US Treasury constant maturity yields and shifts it so its first month matches SOFR. Coupons still to come are projected from its forward rates.
2. At entry, solves for the discount margin at which each loan is worth the price paid.
3. Every quarter, moves that margin with the public high yield spread for the borrower's entry credit quality, and adds the change in the spread for its credit quality now. Credit quality is a score from leverage and interest coverage, placed between the BB, single-B and CCC indices.
4. Values each loan at the lowest of holding it to maturity and repaying it early at the call price on any date the loan allows (price to worst), since a borrower refinances when that is cheaper.
5. Values a loan on its recovery once a sale of the business would no longer repay it, and stops its interest (non-accrual).
6. Splits every loan's change in value each quarter into income, pull to par, base rates, market spreads, credit, impairment and repayments.
7. Adds up the fund: fair value, returns, IRR, the Level 3 disclosure of unobservable inputs, a 50 basis point sensitivity, and what the marks would have shown on the day spreads were widest in each quarter.
8. Writes a self-contained HTML report with inline SVG charts, and CSV files of every table behind it.

## Quick start

```bash
git clone https://github.com/sswnair/private-credit-valuation.git
cd private-credit-valuation
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

private-credit download
private-credit run
```

`download` saves 14 FRED series to `data/cache/`. `run` values the loan book in `data/loan-book/` and writes `output/report.html` with its CSV files. Options for `run`: `--beta` (the share of index spread moves passed into each discount margin, default 1), `--book`, `--cache`, `--out` and `--refresh`.

The repository has no market data in it. ICE does not allow its index data to be republished, so every run downloads the spreads from FRED instead. FRED keeps three years of ICE history, which covers the loan book's first entry in January 2024 until early 2027.

## What the run shows

A run on October 26, 2026, with quarter ends from March 2024 to September 2026:

- The 11 loans still held were worth $255.0m on September 30, 2026, 94.6% of the $269.4m owed on them. The book's IRR since the first loan is 8.0%.
- The loans were bought at discount margins 2.3 points above public high yield bonds of the same implied rating. That premium for lending privately stays in every later mark.
- Interest of $55.2m was more than the whole $44.4m return. Changes in the borrowers' own credit took off $7.8m net, the Fernhill Home Goods impairment $2.0m and wider market spreads $1.5m.
- The 90-day average SOFR fell from 5.35% to 3.68%, and the book's income yield from 11.1% to 8.6%. Values hardly moved with it, because the coupons float.
- Fernhill Home Goods went on non-accrual in the third quarter of 2025 and is valued at 57.5 on its recovery, an IRR of -17.0%. Alder Analytics refinanced at 101 in September 2025, an IRR of 13.0%.
- Four loans are capped at their call price, so a half-point rise in every discount margin would cost $1.8m while a half-point fall would add only $1.3m.
- The quarter ends missed two sell-offs. On August 5, 2024 and April 7, 2025, the loans held would have been worth 3.0% and 4.3% less than at the start of the quarter, and those quarters ended at -0.3% and +0.8%.
- Passing on all of the market's spread moves (beta 1) gives quarterly returns a volatility of 2.7% a year, and ignoring them (beta 0) gives 1.8%. The IRR stays between 8.0% and 8.1%.

## How it is organized

```
sources.py     downloads FRED series, cached in data/cache
data.py        FRED files, the loan book and its checks
curve.py       Treasury zero curve, forward rates, SOFR basis
loans.py       loan terms, payment dates, amortization, calls, payments made
valuation.py   price to worst, calibration, credit score, discount margin, recovery
pipeline.py    every loan at every quarter end, the bridge, fund totals, returns, stress days
report.py      the HTML report and CSV files
cli.py         the private-credit command
```

`scripts/make_loan_book.py` writes the made-up loan book from a short description of each borrower. `docs/formulas.md` lists every formula with its conventions and source.

## Sources

- ICE BofA BB US High Yield Index (BAMLH0A1HYBB), Single-B (BAMLH0A2HYB), CCC & Lower (BAMLH0A3HYC) and US High Yield Index (BAMLH0A0HYM2) option-adjusted spreads, ICE Data Indices, LLC, retrieved from FRED, Federal Reserve Bank of St. Louis: https://fred.stlouisfed.org/series/BAMLH0A0HYM2
- Secured Overnight Financing Rate (SOFR) and 90-day average SOFR (SOFR90DAYAVG), Federal Reserve Bank of New York, retrieved from FRED: https://fred.stlouisfed.org/series/SOFR
- Market yield on US Treasury securities at constant maturity, 1 month to 7 years (DGS1MO to DGS7), Board of Governors of the Federal Reserve System, retrieved from FRED: https://fred.stlouisfed.org/series/DGS2
- FASB ASC 820 and IFRS 13, Fair Value Measurement.

## What it leaves out

- SOFR swap rates. The Treasury curve shifted to SOFR stands in for them.
- Floors are valued at their intrinsic value on the forward curve, with no allowance for rate volatility. SOFR stays well above every floor here.
- The credit score uses two ratios. A valuation firm would also look at size, sector, sponsor support and covenants, and at yields on comparable new loans.
- PIK interest, delayed draw tranches, revolvers and fees on prepayment beyond the call price.
- Impaired loans are valued on one enterprise value multiple, with a fixed 5% cost of sale and one year to recovery.
- Borrower figures are used for the quarter they describe. In practice they arrive a month or two after the quarter end.

## Tests

```bash
pytest
```

64 tests, offline, on made-up market data. They check the arithmetic by hand where they can: a floating rate loan worth exactly par at a margin equal to its spread, a one-quarter loan priced by hand, the credit score and the recovery value, the bridge adding up for every loan and quarter, and the IRR and Modified Dietz returns. A full run on made-up data checks that no ICE series reaches the outputs.

---

Sanjay Nair, CFA · [sswnair.github.io](https://sswnair.github.io)
