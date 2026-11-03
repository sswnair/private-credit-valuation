"""Made-up market data for the tests, so they run without a download."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from private_credit.data import MARKET_COLUMNS, Dataset, load_book


def flat_row(date="2024-03-31", rate=4.0, bb=2.0, b=3.0, ccc=8.0, hy=3.2, sofr=None, sofr_average=None) -> pd.Series:
    """One day of market data: every Treasury yield at `rate`, SOFR at
    `sofr` (default `rate`) and the index spreads as given, all in percent."""
    row = pd.Series({c: float(rate) for c in MARKET_COLUMNS}, name=pd.Timestamp(date))
    row["SOFR"] = rate if sofr is None else sofr
    row["SOFR90DAYAVG"] = row["SOFR"] if sofr_average is None else sofr_average
    row["BAMLH0A1HYBB"], row["BAMLH0A2HYB"], row["BAMLH0A3HYC"], row["BAMLH0A0HYM2"] = bb, b, ccc, hy
    return row


def flat_market(start="2023-10-02", end="2026-10-23", **levels) -> pd.DataFrame:
    """The same levels on every business day."""
    days = pd.bdate_range(start, end)
    row = flat_row(start, **levels)
    frame = pd.DataFrame([row.to_numpy()] * len(days), index=days, columns=row.index)
    frame.index.name = "date"
    return frame


def path(points: dict[str, float], days: pd.DatetimeIndex) -> np.ndarray:
    known = pd.Series(points, dtype=float)
    known.index = pd.to_datetime(known.index)
    return known.reindex(days.union(known.index)).interpolate(method="index").ffill().bfill().reindex(days).to_numpy()


def moving_market(start="2023-10-02", end="2026-10-23") -> pd.DataFrame:
    """Rates that fall in steps from late 2024, and spreads that jump in
    early April 2025 and are back by the end of May."""
    days = pd.bdate_range(start, end)
    steps = [("2023-01-01", 5.31), ("2024-09-19", 4.83), ("2024-11-08", 4.58), ("2024-12-19", 4.33),
             ("2025-09-18", 4.08), ("2025-10-30", 3.83), ("2025-12-11", 3.58)]
    calendar = pd.date_range(pd.Timestamp(start) - pd.Timedelta(days=120), pd.Timestamp(end) + pd.Timedelta(days=400))
    sofr = pd.Series(np.nan, index=calendar)
    for date, level in steps:
        sofr[sofr.index >= pd.Timestamp(date)] = level
    sofr = sofr.ffill().bfill()
    average = sofr.rolling(90).mean()
    ahead = {n: sofr[::-1].rolling(n).mean()[::-1] for n in (30, 91, 182, 365)}
    frame = pd.DataFrame(index=days)
    frame["SOFR"] = sofr.reindex(days).to_numpy()
    frame["SOFR90DAYAVG"] = average.reindex(days).to_numpy()
    frame["DGS1MO"] = ahead[30].reindex(days).to_numpy() - 0.03
    frame["DGS3MO"] = ahead[91].reindex(days).to_numpy() - 0.05
    frame["DGS6MO"] = ahead[182].reindex(days).to_numpy() - 0.05
    frame["DGS1"] = ahead[365].reindex(days).to_numpy() - 0.05
    two = path({"2023-10-02": 5.0, "2024-06-28": 4.7, "2024-09-30": 3.6, "2025-01-10": 4.3, "2025-06-30": 3.8, "2026-10-23": 3.5}, days)
    frame["DGS2"], frame["DGS3"], frame["DGS5"], frame["DGS7"] = two, two + 0.05, two + 0.15, two + 0.3
    shock = path({"2023-10-02": 0, "2025-04-01": 0, "2025-04-08": 1, "2025-05-30": 0, "2026-10-23": 0}, days)
    drift = path({"2023-10-02": 0, "2026-10-23": 1}, days)
    frame["BAMLH0A1HYBB"] = 2.2 - 0.3 * drift + 1.1 * shock
    frame["BAMLH0A2HYB"] = 3.6 - 0.5 * drift + 1.6 * shock
    frame["BAMLH0A3HYC"] = 9.5 - 1.0 * drift + 3.5 * shock
    frame["BAMLH0A0HYM2"] = 3.7 - 0.6 * drift + 1.4 * shock
    frame.index.name = "date"
    return frame[MARKET_COLUMNS]


@pytest.fixture
def market() -> pd.DataFrame:
    return moving_market()


@pytest.fixture
def book() -> Dataset:
    loans, borrowers = load_book()
    return Dataset(moving_market(), loans, borrowers)
