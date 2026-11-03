import io

import numpy as np
import pandas as pd
import pytest

from private_credit import cli
from private_credit.data import (
    MARKET_COLUMNS, combine_market, load_book, market_on, parse_fred_csv, read_loans, validate_book, validate_market,
)

from conftest import moving_market


def test_fred_csv_with_gaps():
    text = "observation_date,SOFR\n2024-01-02,5.40\n2024-01-03,.\n2024-01-04,5.31\n"
    s = parse_fred_csv(text, "SOFR")
    assert s.name == "SOFR"
    assert np.isnan(s.loc["2024-01-03"])
    assert s.loc["2024-01-04"] == pytest.approx(5.31)


def test_older_fred_files_and_a_byte_order_mark():
    s = parse_fred_csv("﻿DATE,DGS2\n2024-01-02,4.33\n")
    assert s.name == "DGS2" and s.iloc[0] == pytest.approx(4.33)


def test_not_a_fred_file():
    with pytest.raises(ValueError):
        parse_fred_csv("when,value\n2024-01-02,1\n")
    with pytest.raises(ValueError):
        parse_fred_csv("observation_date,a,b\n2024-01-02,1,2\n")


def test_gaps_are_filled_from_the_last_value():
    a = pd.Series([1.0, np.nan, 3.0], index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-05"]), name="SOFR")
    frame = combine_market({"SOFR": a})
    assert list(frame.index) == list(pd.bdate_range("2024-01-02", "2024-01-05"))
    assert frame.loc["2024-01-03", "SOFR"] == 1.0
    assert frame.loc["2024-01-04", "SOFR"] == 1.0


def test_market_on_takes_the_last_day_on_or_before():
    market = moving_market()
    assert market_on(market, "2024-03-31").name == pd.Timestamp("2024-03-29")
    with pytest.raises(ValueError):
        market_on(market, "2020-01-01")


def test_the_loan_book_is_valid():
    loans, borrowers = load_book()
    assert len(loans) == 12 and loans["loan_id"].is_unique
    assert set(borrowers["loan_id"]) == set(loans["loan_id"])


def test_bad_loan_books_are_refused():
    loans, borrowers = load_book()
    broken = loans.copy()
    broken.loc[1, "loan_id"] = broken.loc[0, "loan_id"]
    with pytest.raises(ValueError, match="twice"):
        validate_book(broken, borrowers)
    broken = loans.copy()
    broken.loc[0, "hold"] = broken.loc[0, "facility"] + 1
    with pytest.raises(ValueError, match="hold"):
        validate_book(broken, borrowers)
    broken = borrowers.copy()
    broken.loc[0, "ebitda"] = -1
    with pytest.raises(ValueError, match="EBITDA"):
        validate_book(loans, broken)
    late = borrowers[~((borrowers["loan_id"] == "L03") & (borrowers["quarter"] < "2024-06-30"))]
    with pytest.raises(ValueError, match="L03 needs borrower figures"):
        validate_book(loans, late)


def test_loans_made_before_the_market_data_starts_are_refused():
    loans, _ = load_book()
    with pytest.raises(ValueError, match="three years"):
        validate_market(moving_market(start="2024-06-03"), loans)


def test_empty_repaid_columns_read_as_missing():
    text = (
        "loan_id,borrower,sector,facility,hold,senior_ahead,entry_date,entry_price,spread_bp,floor_pct,maturity,amort_pct,"
        "call_schedule,ev_multiple,repaid_on,repaid_price\n"
        "X1,A,B,100,10,0,2024-02-15,99,550,0.75,2030-02-15,1,,9,,\n"
    )
    loans = read_loans(io.StringIO(text))
    assert pd.isna(loans.loc[0, "repaid_on"]) and pd.isna(loans.loc[0, "repaid_price"])


def write_cache(folder, market: pd.DataFrame) -> None:
    """The market saved as FRED would send it, one file per series."""
    (folder / "fred").mkdir(parents=True)
    for series in MARKET_COLUMNS:
        frame = pd.DataFrame({"observation_date": market.index.strftime("%Y-%m-%d"), series: market[series].round(4).astype(str)})
        frame.to_csv(folder / "fred" / f"{series}.csv", index=False)


def test_run_from_a_cache_writes_the_report(tmp_path, capsys):
    write_cache(tmp_path / "cache", moving_market())
    code = cli.main(["run", "--cache", str(tmp_path / "cache"), "--out", str(tmp_path / "out")])
    assert code == 0
    printed = capsys.readouterr().out
    assert "Valued 12 loans at 11 quarter ends" in printed
    report = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert report.startswith("<!doctype html>") and "</html>" in report
    for name in ("marks.csv", "bridge.csv", "fund_quarters.csv", "payments.csv", "loans.csv", "level3.csv", "beta.csv"):
        assert (tmp_path / "out" / name).exists()


def test_the_outputs_carry_no_index_spread_series(tmp_path):
    # ICE does not allow its index data to be republished, so no output file
    # may hold one of its series.
    write_cache(tmp_path / "cache", moving_market())
    cli.main(["run", "--cache", str(tmp_path / "cache"), "--out", str(tmp_path / "out")])
    for path in (tmp_path / "out").glob("*.csv"):
        columns = set(path.read_text(encoding="utf-8").splitlines()[0].split(","))
        assert not columns & {"BAMLH0A1HYBB", "BAMLH0A2HYB", "BAMLH0A3HYC", "BAMLH0A0HYM2", "high_yield", "spreads"}, path.name


def test_a_missing_cache_and_no_network_is_a_clean_error(tmp_path, monkeypatch, capsys):
    from private_credit import sources

    def offline(*args, **kwargs):
        raise OSError("no network")

    monkeypatch.setattr(sources, "fetch", offline)
    code = cli.main(["run", "--cache", str(tmp_path / "empty"), "--out", str(tmp_path / "out")])
    assert code == 1
    assert "no network" in capsys.readouterr().err
