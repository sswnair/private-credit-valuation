"""Reading the FRED downloads and the loan book.

The parsers here are pure: they take text and return tables. `build_dataset`
ties them to the downloads in `sources`. The loan book in data/loan-book is
made up. The market data is not in the repository: ICE does not allow its
index data to be republished, so every run reads the series that
`private-credit download` saved in data/cache.
"""

from __future__ import annotations

import dataclasses
import io
import pathlib

import numpy as np
import pandas as pd

BOOK_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "loan-book"

SPREADS = {"BB": "BAMLH0A1HYBB", "B": "BAMLH0A2HYB", "CCC": "BAMLH0A3HYC"}
HIGH_YIELD = "BAMLH0A0HYM2"
SOFR, SOFR_AVERAGE = "SOFR", "SOFR90DAYAVG"
TREASURIES = ("DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7")
MARKET_COLUMNS = [*SPREADS.values(), HIGH_YIELD, SOFR, SOFR_AVERAGE, *TREASURIES]

LOAN_COLUMNS = [
    "loan_id", "borrower", "sector", "facility", "hold", "senior_ahead", "entry_date", "entry_price",
    "spread_bp", "floor_pct", "maturity", "amort_pct", "call_schedule", "ev_multiple",
    "repaid_on", "repaid_price",
]
BORROWER_COLUMNS = ["loan_id", "quarter", "ebitda", "net_debt"]


@dataclasses.dataclass
class Dataset:
    """Everything a run needs.

    market     daily FRED series in percent, one column per series, each gap
               filled from the last value published before it
    loans      the loan terms, one row per loan, amounts in millions of US dollars
    borrowers  each borrower's last-twelve-months EBITDA and net debt at
               quarter ends, in millions of US dollars
    """

    market: pd.DataFrame
    loans: pd.DataFrame
    borrowers: pd.DataFrame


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
    """The first and last days on which every series has a value."""
    complete = market.dropna()
    if complete.empty:
        raise ValueError("the market series never all have values on the same day")
    return complete.index[0], complete.index[-1]


# ---------------------------------------------------------------------------
# The loan book

def read_loans(text_or_path) -> pd.DataFrame:
    """The loan terms. Dates become timestamps, and a loan that has not been
    repaid has an empty repaid_on and repaid_price."""
    frame = pd.read_csv(text_or_path, keep_default_na=False, na_values=[""], dtype={"loan_id": str, "call_schedule": str})
    missing = set(LOAN_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"loans.csv is missing {sorted(missing)}")
    for col in ("entry_date", "maturity", "repaid_on"):
        frame[col] = pd.to_datetime(frame[col])
    frame["repaid_price"] = frame["repaid_price"].astype(float)
    return frame[LOAN_COLUMNS]


def read_borrowers(text_or_path) -> pd.DataFrame:
    frame = pd.read_csv(text_or_path, dtype={"loan_id": str})
    missing = set(BORROWER_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"borrowers.csv is missing {sorted(missing)}")
    frame["quarter"] = pd.to_datetime(frame["quarter"])
    return frame[BORROWER_COLUMNS].sort_values(["loan_id", "quarter"]).reset_index(drop=True)


def validate_book(loans: pd.DataFrame, borrowers: pd.DataFrame) -> None:
    """Stops on a loan book that cannot be valued as given."""
    if loans["loan_id"].duplicated().any():
        raise ValueError("a loan_id appears twice in loans.csv")
    if ((loans["hold"] <= 0) | (loans["hold"] > loans["facility"])).any():
        raise ValueError("every hold must be positive and no larger than its facility")
    if (loans["senior_ahead"] < 0).any():
        raise ValueError("senior_ahead cannot be negative")
    if (loans["maturity"] <= loans["entry_date"]).any():
        raise ValueError("a loan matures before it is made")
    if ((loans["entry_price"] <= 50) | (loans["entry_price"] > 105)).any():
        raise ValueError("entry prices are percent of par and must be above 50 and at most 105")
    if ((loans["amort_pct"] < 0) | (loans["amort_pct"] > 25)).any():
        raise ValueError("amort_pct is percent of the original principal a year, between 0 and 25")
    if (loans["ev_multiple"] <= 0).any():
        raise ValueError("ev_multiple must be positive")
    repaid = loans["repaid_on"].notna()
    if (loans.loc[repaid, "repaid_on"] <= loans.loc[repaid, "entry_date"]).any():
        raise ValueError("a loan is repaid before it is made")
    if (loans.loc[repaid, "repaid_on"] > loans.loc[repaid, "maturity"]).any():
        raise ValueError("a loan is repaid after it matures")
    if loans.loc[repaid, "repaid_price"].isna().any():
        raise ValueError("a repaid loan needs a repaid_price")
    unknown = set(borrowers["loan_id"]) - set(loans["loan_id"])
    if unknown:
        raise ValueError(f"borrowers.csv has figures for unknown loans {sorted(unknown)}")
    if ((borrowers["ebitda"] <= 0) | (borrowers["net_debt"] < 0)).any():
        raise ValueError("EBITDA must be positive and net debt not negative")
    for loan_id, entry in zip(loans["loan_id"], loans["entry_date"]):
        quarters = borrowers.loc[borrowers["loan_id"] == loan_id, "quarter"]
        if quarters.empty or quarters.min() > entry:
            raise ValueError(f"{loan_id} needs borrower figures for a quarter end on or before its entry date")


def validate_market(market: pd.DataFrame, loans: pd.DataFrame) -> None:
    missing = set(MARKET_COLUMNS) - set(market.columns)
    if missing:
        raise ValueError(f"market data is missing {sorted(missing)}")
    first, _ = full_coverage(market)
    early = loans.loc[loans["entry_date"] < first, "loan_id"]
    if not early.empty:
        raise ValueError(
            f"the market data starts on {first:%Y-%m-%d}, after the entry date of {', '.join(early)}. "
            "FRED keeps only the last three years of the ICE BofA series, so loans made before that "
            "cannot be calibrated from a FRED download."
        )


def load_book(folder: pathlib.Path | str = BOOK_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = pathlib.Path(folder)
    loans, borrowers = read_loans(folder / "loans.csv"), read_borrowers(folder / "borrowers.csv")
    validate_book(loans, borrowers)
    return loans, borrowers


def build_dataset(cache: pathlib.Path, book: pathlib.Path = BOOK_DIR, refresh: bool = False) -> Dataset:
    """The FRED series from the cache (downloading any that are missing) and
    the loan book from its folder."""
    from . import sources

    series = {s: parse_fred_csv(sources.fred_series(s, cache, refresh), s) for s in MARKET_COLUMNS}
    market = combine_market(series)
    loans, borrowers = load_book(book)
    validate_market(market, loans)
    return Dataset(market, loans, borrowers)
