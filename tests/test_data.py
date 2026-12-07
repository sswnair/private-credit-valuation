import pathlib

import numpy as np
import pandas as pd
import pytest

from private_credit import cli
from private_credit import sec
from private_credit.data import (
    MARKET_COLUMNS, build_dataset, combine_market, last_published, load_schedules, market_on, parse_fred_csv,
)

from conftest import LOANS, fund_table, moving_market, schedule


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


def write_cache(folder, market):
    """The market saved as FRED would send it, one file per series."""
    (folder / "fred").mkdir(parents=True)
    for series in MARKET_COLUMNS:
        frame = pd.DataFrame({"observation_date": market.index.strftime("%Y-%m-%d"), series: market[series].round(4).astype(str)})
        frame.to_csv(folder / "fred" / f"{series}.csv", index=False)


def write_schedules(folder, dates=("2025-03-31", "2025-06-30", "2025-09-30")):
    filings = [sec.Filing(schedule(d, LOANS), fund_table([d])) for d in dates]
    sec.write_schedules(filings, folder)


def test_schedules_load_by_date(tmp_path):
    write_schedules(tmp_path)
    schedules, fund = load_schedules(tmp_path)
    assert list(schedules) == [pd.Timestamp(d) for d in ("2025-03-31", "2025-06-30", "2025-09-30")]
    assert len(schedules[pd.Timestamp("2025-06-30")]) == len(LOANS)
    assert list(fund["date"]) == list(schedules)
    with pytest.raises(ValueError):
        load_schedules(tmp_path / "missing")


def test_the_market_ends_on_the_last_day_every_series_has_published(tmp_path):
    market = moving_market("2025-01-02", "2025-12-31")
    write_cache(tmp_path / "cache", market)
    short = pd.read_csv(tmp_path / "cache" / "fred" / "DGS7.csv")
    short.iloc[:-3].to_csv(tmp_path / "cache" / "fred" / "DGS7.csv", index=False)
    write_schedules(tmp_path / "bxsl")
    data = build_dataset(tmp_path / "cache", tmp_path / "bxsl")
    assert data.market.index[-1] == market.index[-4]
    raw = {"A": pd.Series([1.0, 2.0], index=pd.to_datetime(["2025-01-02", "2025-01-03"])),
           "B": pd.Series([1.0, np.nan], index=pd.to_datetime(["2025-01-02", "2025-01-03"]))}
    assert last_published(raw) == pd.Timestamp("2025-01-02")


def test_the_real_schedules_are_in_the_repository():
    schedules, fund = load_schedules()
    assert len(schedules) >= 2
    last = schedules[max(schedules)]
    assert (last["section"] == "First Lien Debt").sum() > 100
    assert fund["nav_per_share"].notna().all()


def test_run_from_a_cache_writes_the_report(tmp_path, capsys):
    write_cache(tmp_path / "cache", moving_market())
    write_schedules(tmp_path / "bxsl")
    code = cli.main(["run", "--cache", str(tmp_path / "cache"), "--schedules", str(tmp_path / "bxsl"), "--out", str(tmp_path / "out")])
    assert code == 0
    printed = capsys.readouterr().out
    assert f"Re-marked {len(LOANS)} BXSL first lien loans from 2025-09-30" in printed
    report = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert report.startswith("<!doctype html>") and "</html>" in report
    for name in ("live_loans.csv", "live_path.csv", "backtest_loans.csv", "backtest_quarters.csv", "beta.csv", "level3.csv", "summary.json"):
        assert (tmp_path / "out" / name).exists()


def test_the_outputs_carry_no_index_spread_series(tmp_path):
    # ICE does not allow its index data to be republished, so no output file
    # may hold one of its series.
    write_cache(tmp_path / "cache", moving_market())
    write_schedules(tmp_path / "bxsl")
    cli.main(["run", "--cache", str(tmp_path / "cache"), "--schedules", str(tmp_path / "bxsl"), "--out", str(tmp_path / "out")])
    banned = {"BAMLH0A1HYBB", "BAMLH0A2HYB", "BAMLH0A3HYC", "BAMLH0A0HYM2", "high_yield", "spreads", "oas"}
    for path in (tmp_path / "out").glob("*.csv"):
        columns = set(path.read_text(encoding="utf-8").splitlines()[0].split(","))
        assert not columns & banned, path.name
    summary = (tmp_path / "out" / "summary.json").read_text(encoding="utf-8")
    assert not any(name in summary for name in banned)


def test_a_missing_cache_and_no_network_is_a_clean_error(tmp_path, monkeypatch, capsys):
    from private_credit import sources

    def offline(*args, **kwargs):
        raise OSError("no network")

    monkeypatch.setattr(sources, "fetch", offline)
    code = cli.main(["run", "--cache", str(tmp_path / "empty"), "--out", str(tmp_path / "out")])
    assert code == 1
    assert "no network" in capsys.readouterr().err


def test_sec_needs_a_name_and_email(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    code = cli.main(["schedules", "--cache", str(tmp_path / "cache"), "--out", str(tmp_path / "bxsl")])
    assert code == 1
    assert "SEC_USER_AGENT" in capsys.readouterr().err


def test_schedules_from_filings_on_disk(tmp_path, capsys):
    fixture = pathlib.Path(__file__).parent / "fixtures" / "bxsl_sample.htm"
    code = cli.main(["schedules", str(fixture), "--out", str(tmp_path / "bxsl")])
    assert code == 0
    # one 10-Q gives its own quarter end; the prior year end it repeats comes
    # from the filing for that year end when there is one
    assert sorted(p.name for p in (tmp_path / "bxsl").iterdir()) == ["2026-09-30.csv", "fund.csv"]
    assert "2026-09-30.csv: 7 positions, investments at fair value" in capsys.readouterr().out
