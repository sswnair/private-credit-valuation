# BXSL schedules of investments

One CSV per quarter end, read by `private-credit schedules` from Blackstone Secured Lending Fund's Forms 10-Q and 10-K on SEC EDGAR (CIK 0001736035). Each file is the consolidated schedule of investments at that date, one row per position, as filed. `fund.csv` has the fund-level figures for the same dates.

| Quarter end | Filing |
|---|---|
| December 31, 2024 | 10-K for 2024, filed February 26, 2025 |
| March 31, 2025 | 10-Q, filed May 7, 2025 |
| June 30, 2025 | 10-Q, filed August 6, 2025 |
| September 30, 2025 | 10-Q, filed November 10, 2025 |
| December 31, 2025 | 10-Q for March 31, 2026, filed May 7, 2026 (the prior year end it repeats) |
| March 31, 2026 | 10-Q, filed May 7, 2026 |
| June 30, 2026 | 10-Q, filed August 6, 2026 |
| September 30, 2026 | 10-Q, filed November 4, 2026 |

## Schedule columns

| Column | Meaning |
|---|---|
| `date` | the schedule date |
| `position` | the position's name in the filing's XBRL (us-gaap:InvestmentIdentifierAxis) |
| `issuer` | the borrower or issuer, as in the table |
| `section`, `control` | the header the position sits under, for example "First Lien Debt" and "non-controlled/non-affiliated" |
| `industry` | the industry header above the position |
| `footnotes` | the footnote numbers on the row |
| `reference` | the reference rate: `SOFR`, `E` (EURIBOR), `S` (SONIA) and others as the filing abbreviates them |
| `currency` | `USD` unless the row names another currency |
| `spread`, `rate`, `pik_rate`, `floor` | decimals: spread over the reference rate, the all-in rate on the date, the part paid in kind, and the floor from the footnotes |
| `acquired`, `maturity` | acquisition and maturity dates |
| `par`, `shares`, `cost`, `fair_value` | dollars (the filing's tables are in thousands) |
| `net_assets_share` | fair value as a share of net assets, decimal |
| `non_accrual`, `unfunded`, `last_out` | footnote flags: loan on non-accrual at the date, position partly or wholly unfunded, last-out piece of a loan |

The schedules also list cash equivalents under "Cash and Cash Equivalents".

## fund.csv

| Column | Meaning |
|---|---|
| `net_assets`, `nav_per_share` | net assets in dollars and net asset value per share |
| `fair_value` | total investments at fair value, dollars |
| `l3_yield_min`, `l3_yield_max`, `l3_yield_average` | the range and weighted average of the discount rates BXSL used for first lien loans valued by yield analysis (its Level 3 inputs table), decimals |
