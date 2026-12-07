"""Reading the FRED downloads and BXSL's schedules of investments.

The parsers here are pure: they take text or files and return tables.
`build_dataset` ties them to the downloads in `sources`.

Schedules
    data/bxsl/ holds one CSV per quarter end, read by `private-credit
    schedules` from BXSL's 10-Q and 10-K filings, plus fund.csv. They are
    public SEC filings and are kept in the repository.

Market data
    Not in the repository: ICE does not allow its index data to be
    republished, so every run reads the series that `private-credit
    download` saved in data/cache.
"""

from __future__ import annotations

import dataclasses
import io
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCHEDULE_DIR = ROOT / "data" / "bxsl"

SPREADS = {"BB": "BAMLH0A1HYBB", "B": "BAMLH0A2HYB", "CCC": "BAMLH0A3HYC", "HY": "BAMLH0A0HYM2"}
SOFR, SOFR_AVERAGE = "SOFR", "SOFR90DAYAVG"
TREASURIES = ("DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7")
MARKET_COLUMNS = [*SPREADS.values(), SOFR, SOFR_AVERAGE, *TREASURIES]


@dataclasses.dataclass
class Dataset:
    """Everything a run needs.

    market     daily FRED series in percent, one column per series, each gap
               filled from the last value published before it
    schedules  BXSL's schedule of investments at each quarter end, one row
               per position (see sec.py for the columns)
    fund       net assets, NAV per share, total fair value and the Level 3
               discount rates BXSL reported at each quarter end
    """

    market: pd.DataFrame
    schedules: dict[pd.Timestamp, pd.DataFrame]
    fund: pd.DataFrame


# ---------------------------------------------------------------------------
# FRED

def parse_fred_csv(text: str, series: str | None = None) -> pd.Series:
    """One series from FRED's fredgraph.csv download.

    The file has a date column (observation_date, or DATE in older files)
    and one value column. Days with no value are marked "." or left empty and
    come back as NaN. Values stay in FRED's units, here percent.
    """
    frame = pd.read_csv(io.StringIO(text.lstrip("﻿")), dtype=str)
    if frame.shape[1] != 2:
        raise ValueError(f"expected a date column and one value column, got {list(frame.columns)}")
    date_col, value_col = frame.columns
    if str(date_col).strip().lower() not in ("observation_date", "date"):
        raise ValueError(f"not a FRED file: first column is {date_col!r}")
    values = pd.to_numeric(frame[value_col].str.strip().replace(".", None), errors="coerce")
    out = pd.Series(values.to_numpy(dtype=float), index=pd.to_datetime(frame[date_col]), name=series or str(value_col).strip())
    out.index.name = "date"
    return out.sort_index()


def combine_market(series: dict[str, pd.Series]) -> pd.DataFrame:
    """The series side by side on business days, each gap filled from the
    last value published before it (holidays, and days a series is late).
    Days before a series starts stay empty."""
    frame = pd.DataFrame(series).sort_index()
    frame = frame.reindex(pd.bdate_range(frame.index.min(), frame.index.max())).ffill()
    frame.index.name = "date"
    return frame[[c for c in MARKET_COLUMNS if c in frame.columns]]


def market_on(market: pd.DataFrame, date) -> pd.Series:
    """The market inputs for a date: the last row on or before it."""
    date = pd.Timestamp(date)
    known = market.loc[:date]
    if known.empty:
        raise ValueError(f"no market data on or before {date:%Y-%m-%d}")
    row = known.iloc[-1]
    if row.isna().any():
        missing = ", ".join(row.index[row.isna()])
        raise ValueError(f"no value for {missing} on or before {date:%Y-%m-%d}")
    return row


def full_coverage(market: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The first and last days on which every series has a value. The last
    is the last day every series has actually published: a forward-filled
    value does not count."""
    complete = market.dropna()
    if complete.empty:
        raise ValueError("the market series never all have values on the same day")
    return complete.index[0], complete.index[-1]


def last_published(raw: dict[str, pd.Series]) -> pd.Timestamp:
    """The latest day on which every series has published a value."""
    return min(s.dropna().index.max() for s in raw.values())


# ---------------------------------------------------------------------------
# Schedules

def load_schedules(folder: pathlib.Path | str = SCHEDULE_DIR) -> tuple[dict[pd.Timestamp, pd.DataFrame], pd.DataFrame]:
    from .sec import read_fund_csv, read_schedule_csv

    folder = pathlib.Path(folder)
    schedules = {}
    for path in sorted(folder.glob("????-??-??.csv")):
        schedules[pd.Timestamp(path.stem)] = read_schedule_csv(path)
    if not schedules:
        raise ValueError(f"no schedules in {folder}; run private-credit schedules first")
    return schedules, read_fund_csv(folder / "fund.csv")


def build_dataset(cache: pathlib.Path, schedules: pathlib.Path = SCHEDULE_DIR, refresh: bool = False) -> Dataset:
    """The FRED series from the cache (downloading any that are missing) and
    the schedules from their folder. The market data ends on the last day
    every series has published."""
    from . import sources

    raw = {s: parse_fred_csv(sources.fred_series(s, cache, refresh), s) for s in MARKET_COLUMNS}
    market = combine_market(raw).loc[: last_published(raw)]
    tables, fund = load_schedules(schedules)
    return Dataset(market, tables, fund)
