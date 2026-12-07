"""The parser, on real rows from BXSL's 10-Q for September 30, 2026
(tests/fixtures/bxsl_sample.htm). Expected values are as printed in the
filing's schedule of investments, in thousands of dollars."""

import pathlib
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest

from private_credit import sec

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "bxsl_sample.htm"


@pytest.fixture(scope="module")
def filing():
    return sec.parse_filing(FIXTURE)


def row(frame, issuer, date="2026-09-30", n=0):
    found = frame[(frame["issuer"] == issuer) & (frame["date"] == pd.Timestamp(date))]
    return found.iloc[n]


def test_every_position_and_nothing_else(filing):
    s = filing.schedule
    assert len(s) == 8  # the industry subtotal row is not a position
    assert (s["date"] == pd.Timestamp("2026-09-30")).sum() == 7
    assert (s["date"] == pd.Timestamp("2025-12-31")).sum() == 1


def test_a_first_lien_loan(filing):
    r = row(filing.schedule, "Corfin Holdings, Inc.")
    assert r["section"] == "First Lien Debt"
    assert r["control"] == "non-controlled/non-affiliated"
    assert r["industry"] == "Aerospace & Defense"
    assert r["footnotes"] == "4 10"
    assert r["reference"] == "SOFR" and r["currency"] == "USD"
    assert r["spread"] == pytest.approx(0.0525)
    assert r["rate"] == pytest.approx(0.0925)
    assert r["floor"] == pytest.approx(0.0075)  # footnote (10)
    assert r["acquired"] == pd.Timestamp("2020-02-05")
    assert r["maturity"] == pd.Timestamp("2027-12-27")
    assert r["par"] == pytest.approx(259_218_000)
    assert r["cost"] == pytest.approx(258_596_000)
    assert r["fair_value"] == pytest.approx(259_218_000)
    assert r["net_assets_share"] == pytest.approx(0.0441)
    assert not r["non_accrual"] and not r["unfunded"]


def test_footnotes_set_the_flags(filing):
    s = filing.schedule
    assert row(s, "Frontgrade Technologies Holdings, Inc.")["unfunded"]  # (7)
    assert row(s, "Endeavor Schools Holdings, LLC")["non_accrual"]  # (17)
    assert row(s, "Endeavor Schools Holdings, LLC")["floor"] == pytest.approx(0.01)  # (11)
    env = row(s, "ENV Bidco, AB")
    assert env["reference"] == "E" and env["currency"] == "EUR"
    assert env["floor"] == 0.0  # (8) no floor


def test_payment_in_kind(filing):
    seko = row(filing.schedule, "SEKO Global Logistics Network, LLC")
    assert seko["pik_rate"] == pytest.approx(0.1076)
    assert seko["rate"] == pytest.approx(0.1076)  # all of it paid in kind


def test_equity_has_no_maturity(filing):
    eq = row(filing.schedule, "Micross Topco, Inc. - Common Equity")
    assert eq["section"] == "Equity and other"
    assert np.isnan(eq["par"]) and pd.isna(eq["maturity"])
    assert eq["acquired"] == pd.Timestamp("2022-03-28")
    assert eq["fair_value"] == pytest.approx(7_012_000)


def test_the_prior_year_end_reads_its_own_footnotes(filing):
    r = row(filing.schedule, "Corfin Holdings, Inc.", "2025-12-31")
    assert r["par"] == pytest.approx(261_290_000)
    assert r["rate"] == pytest.approx(0.0907)
    assert r["floor"] == pytest.approx(0.0075)  # (10) as of December 31, 2025
    assert not r["non_accrual"]


def test_fund_figures(filing):
    f = filing.fund.set_index("date").loc[pd.Timestamp("2026-09-30")]
    assert f["nav_per_share"] == pytest.approx(25.25)
    assert f["net_assets"] == pytest.approx(5_883_581_000)
    assert f["fair_value"] == pytest.approx(12_946_234_000)
    assert (f["l3_yield_min"], f["l3_yield_max"], f["l3_yield_average"]) == pytest.approx((0.0742, 0.479, 0.1095))


def nonfraction(text, **attrs):
    el = ET.Element(sec.IX + "nonFraction", attrs)
    el.text = text
    return el


def test_fact_values():
    assert sec.fact_value(nonfraction("1,234", scale="3")) == 1_234_000
    assert sec.fact_value(nonfraction("5.25", scale="-2")) == pytest.approx(0.0525)
    assert sec.fact_value(nonfraction("30", scale="3", sign="-")) == -30_000
    assert sec.fact_value(nonfraction("—", scale="3", format="ixt:fixed-zero")) == 0.0
    assert sec.fact_value(nonfraction("1.234,5", format="ixt:num-comma-decimal")) == pytest.approx(1234.5)


def test_footnote_wording():
    text = ("(8) There are no interest rate floors on these investments. "
            "(9) The interest rate floor on these investments as of March 31, 2026 was 0.50 %. "
            "(9) The interest rate floor on these investments as of December 31, 2025 was 0.75 %. "
            "(17) Loan was on non-accrual status as of March 31, 2026.")
    notes = sec.read_footnotes(text)
    assert notes.floor(pd.Timestamp("2026-03-31"), [4, 9]) == pytest.approx(0.005)
    assert notes.floor(pd.Timestamp("2025-12-31"), [9]) == pytest.approx(0.0075)
    assert notes.floor(pd.Timestamp("2026-03-31"), [8]) == 0.0
    assert np.isnan(notes.floor(pd.Timestamp("2026-03-31"), [4]))
    assert (pd.Timestamp("2026-03-31"), 17) in notes.non_accrual
    assert (pd.Timestamp("2025-12-31"), 17) not in notes.non_accrual


def test_schedules_round_trip_and_prefer_a_filings_own_date(filing, tmp_path):
    later = sec.Filing(filing.schedule.assign(fair_value=filing.schedule["fair_value"] + 1), filing.fund)
    earlier_own = sec.Filing(filing.schedule[filing.schedule["date"] == pd.Timestamp("2025-12-31")], filing.fund.iloc[0:0])
    written = sec.write_schedules([earlier_own, later], tmp_path)
    assert [p.name for p in written] == ["2025-12-31.csv", "2026-09-30.csv", "fund.csv"]
    dec = sec.read_schedule_csv(tmp_path / "2025-12-31.csv")
    assert dec["fair_value"].iloc[0] == pytest.approx(261_290_000)  # from the filing whose own date it is
    sep = sec.read_schedule_csv(tmp_path / "2026-09-30.csv")
    assert len(sep) == 7 and sep["non_accrual"].sum() == 1
    assert sep["maturity"].dtype.kind == "M"
    fund = sec.read_fund_csv(tmp_path / "fund.csv")
    assert list(fund["date"]) == [pd.Timestamp("2026-09-30")]
