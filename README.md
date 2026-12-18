# Private credit valuation

[![tests](https://github.com/sswnair/private-credit-valuation/actions/workflows/tests.yml/badge.svg)](https://github.com/sswnair/private-credit-valuation/actions/workflows/tests.yml)

Takes the first lien loans of Blackstone Secured Lending Fund (BXSL), a business development company, from the schedules of investments in its 10-Q and 10-K filings, and values them by the yield method. Each loan's discount margin is calibrated to BXSL's own mark at the quarter end. The loans are then re-marked every business day with the Treasury curve, SOFR and the ICE BofA single-B high yield spread, and the re-marks are checked against the marks BXSL reported a quarter later.

All the data is real. The loans and marks come from SEC EDGAR, and the market data from FRED.

## Quick start

```bash
git clone https://github.com/sswnair/private-credit-valuation.git
cd private-credit-valuation
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

private-credit download
private-credit run
```

`download` saves 14 FRED series to `data/cache/`. `run` re-marks the loans in `data/bxsl/` and writes `output/report.html`, `output/summary.json` and the CSV files behind the report. Options for `run`: `--index` (the ICE BofA index whose spread moves the loans: `BB`, `B`, `CCC` or `HY`, default `B`), `--schedules`, `--cache`, `--out` and `--refresh`.

FRED's graph download sometimes stops answering programs; in December 2026 it stopped answering GitHub's servers. FRED's API doesn't, and a key is free from [fredaccount.stlouisfed.org](https://fredaccount.stlouisfed.org/apikeys). With the key in `FRED_API_KEY`, `download` uses the API and falls back to the graph download. Every request gets three tries, and nothing is cached unless it reads as a FRED file.

The schedules in `data/bxsl/` were read from BXSL's filings for December 31, 2024 to September 30, 2026. To read the latest filings again:

```bash
export SEC_USER_AGENT="Your Name your.email@example.com"
private-credit schedules
```

The SEC asks every program that reads EDGAR for a name and an email address. `schedules` downloads BXSL's last eight 10-Q and 10-K filings into `data/cache/sec/` and writes one CSV per quarter end. It also reads filings already on disk: `private-credit schedules path/to/bxsl-20260930.htm`.

The repository has no market data in it. ICE does not allow its index data to be republished, so every run downloads the spreads from FRED, and the report shows only values worked out from them. FRED keeps three years of ICE history; quarters older than that drop out of the backtest.

## What the run shows

A run on December 3, 2026, the last day every FRED series had published:

![BXSL's performing first lien loans since September 30, 2026](docs/live.svg)

- **Calibration.** 305 performing first lien SOFR loans, $11.3bn of par, at a par-weighted price of 97.70 on September 30, 2026. Their calibrated yields average 11.21%, weighted by fair value. BXSL reported a weighted average discount rate of 10.95% for first lien loans valued by yield analysis. The two have stayed within 0.7 percentage points of each other at every quarter end since December 2024.
- **At public spreads.** Moving every discount margin one for one with the single-B spread takes the loans to 96.10 by December 3, 2026: $181.3m, or $0.78 a BXSL share, below their reported marks. Wider spreads account for $197.9m of it; pull to par adds back $17.4m.
- **BXSL's marks do not follow public spreads.** Over seven quarters, a least squares fit finds BXSL's marks passed on none of the single-B spread's moves. Re-marking with the full move missed BXSL's next marks by 1.96 points a loan on average. Assuming no change missed by 0.80.
- **Losses come loan by loan.** The median loan's mark did not change in six of the seven quarters. Loan-specific markdowns on loans BXSL kept came to $489m over the seven quarters, $152m of it in the first quarter of 2026. In every quarter the ten largest markdowns made up more than half of the total.

![BXSL's quarterly mark changes against the change at public spreads](docs/quarters.svg)

The live site reruns this every weekday evening.

## How it is organized

| Module | What it does |
|---|---|
| `sources.py` | Downloads from FRED and SEC EDGAR, with a cache. The only module that touches the network. |
| `sec.py` | Reads the schedule of investments from a filing's inline XBRL: tagged par, cost, fair value, spread and rates, plus the dates, reference rate and footnotes from the same table row. |
| `data.py` | Reads the FRED files and the schedule CSVs into one dataset. |
| `curve.py` | Bootstraps a zero curve from Treasury yields and projects SOFR forwards. |
| `loans.py` | Picks the first lien SOFR loans out of a schedule and merges positions into loans. |
| `valuation.py` | The yield method: prices, calibration to a mark, yields and spread duration, for one loan or a whole book at once. |
| `pipeline.py` | Calibrates every quarter end, re-marks, runs the backtest, fits the pass-through and re-marks the latest book daily. |
| `report.py` | The HTML report, `summary.json` and the CSV files. |
| `cli.py` | The `private-credit` command. |

`docs/formulas.md` has every formula and convention. `data/bxsl/README.md` describes the schedule files. `scripts/make_figures.py` draws the two figures above from a run's output.

## Sources

- Blackstone Secured Lending Fund, Forms 10-Q and 10-K, consolidated schedules of investments and fair value notes, SEC EDGAR: https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001736035&type=10-&dateb=&owner=include&count=40
- SEC, Accessing EDGAR Data (fair access and User-Agent): https://www.sec.gov/os/accessing-edgar-data
- ICE BofA BB US High Yield Index (BAMLH0A1HYBB), Single-B (BAMLH0A2HYB), CCC & Lower (BAMLH0A3HYC) and US High Yield Index (BAMLH0A0HYM2) option-adjusted spreads, ICE Data Indices, LLC, retrieved from FRED, Federal Reserve Bank of St. Louis: https://fred.stlouisfed.org/series/BAMLH0A2HYB
- Secured Overnight Financing Rate (SOFR) and 90-day average SOFR (SOFR90DAYAVG), Federal Reserve Bank of New York, retrieved from FRED: https://fred.stlouisfed.org/series/SOFR
- Market yield on US Treasury securities at constant maturity, 1 month to 7 years (DGS1MO to DGS7), Board of Governors of the Federal Reserve System, retrieved from FRED: https://fred.stlouisfed.org/series/DGS2
- FASB ASC 820, Fair Value Measurement.

## What it leaves out

- Payment dates, amortization and call protection. The schedule does not give them, so every loan pays on calendar quarter ends and repays at maturity. Most loans are repaid early, which would make them less sensitive to spreads than they are here.
- Loans in euros, sterling and other currencies, second lien and unsecured debt, and equity. Loans on non-accrual or due within three months are held at their marks.
- Loan spreads. High yield bond spreads stand in for the market for comparable credit, and SOFR forwards come from the Treasury curve shifted to SOFR, not from SOFR swaps.
- The undrawn part of a delayed draw or revolving position. Its fair value is in the filed fair value but not in par, so a partly drawn position can look a few cents cheaper than it is.
- BXSL's net asset value. The value at public spreads covers the performing first lien loans only; net asset value also moves with income, other investments, debt and distributions.

## Tests

```bash
pytest
```

64 tests, offline. The parser is tested on real rows of BXSL's September 30, 2026 10-Q, cut down to a few positions (`tests/fixtures/bxsl_sample.htm`). The valuation tests work the arithmetic by hand: a floating rate loan worth exactly par at a discount margin equal to its spread, and a two-quarter loan priced by hand. The array pricer is checked against the loan-by-loan one, and the backtest recovers a pass-through built into made-up marks. A full run on made-up market data checks that no ICE series reaches the outputs. The downloads are tested for the API and the graph download, the fallback between them, the tries, and the key staying out of every message.

---

Sanjay Nair, CFA · [sswnair.github.io](https://sswnair.github.io)
