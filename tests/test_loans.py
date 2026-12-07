import pathlib

import pandas as pd
import pytest

from private_credit import loans, sec

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "bxsl_sample.htm"


def loan(maturity="2026-02-15", spread=0.05, floor=0.0075):
    return loans.Loan("x", "X", "Software", spread, floor, pd.Timestamp(maturity))


def test_periods_from_a_quarter_end():
    assert loan().periods("2025-09-30") == [
        (pd.Timestamp("2025-09-30"), pd.Timestamp("2025-12-31")),
        (pd.Timestamp("2025-12-31"), pd.Timestamp("2026-02-15")),
    ]


def test_periods_from_inside_a_quarter():
    periods = loan().periods("2025-11-10")
    assert periods[0] == (pd.Timestamp("2025-09-30"), pd.Timestamp("2025-12-31"))
    assert periods[-1] == (pd.Timestamp("2025-12-31"), pd.Timestamp("2026-02-15"))


def test_maturing_on_a_quarter_end_and_after_maturity():
    assert loan("2026-03-31").periods("2025-12-31") == [(pd.Timestamp("2025-12-31"), pd.Timestamp("2026-03-31"))]
    assert loan().periods("2026-02-15") == []


def test_coupon_has_a_floor():
    assert loan().coupon_rate(0.04) == pytest.approx(0.09)
    assert loan().coupon_rate(0.001) == pytest.approx(0.0575)


def test_the_book_from_real_rows():
    s = sec.parse_filing(FIXTURE).schedule
    b = loans.book(s[s["date"] == pd.Timestamp("2026-09-30")]).set_index("issuer")
    # euro loans and equity are left out; the two Corfin positions are one loan
    assert sorted(b.index) == ["Corfin Holdings, Inc.", "Endeavor Schools Holdings, LLC",
                               "Frontgrade Technologies Holdings, Inc.", "SEKO Global Logistics Network, LLC"]
    corfin = b.loc["Corfin Holdings, Inc."]
    assert corfin["positions"] == 2
    assert corfin["par"] == pytest.approx(259_218_000 + 1_552_000)
    assert corfin["price"] == pytest.approx(100.0)
    assert b.loc["Frontgrade Technologies Holdings, Inc.", "price"] == pytest.approx(100 * 2_359 / 2_452)
    assert b.loc["Endeavor Schools Holdings, LLC", "non_accrual"]
    assert b.loc["SEKO Global Logistics Network, LLC", "pik"]
    assert corfin["loan_id"] == "Corfin Holdings, Inc. | 2027-12-27 | S+525 | floor 0.75"


def test_positions_merge_by_par():
    rows = pd.DataFrame({
        "date": pd.Timestamp("2026-06-30"), "position": ["a 1", "a 2"], "issuer": "A", "industry": "Software",
        "spread": 0.05, "floor": 0.01, "maturity": pd.Timestamp("2030-01-01"), "par": [300.0, 100.0],
        "cost": [300.0, 100.0], "fair_value": [297.0, 95.0], "non_accrual": [False, True], "pik_rate": 0.0,
    })
    merged = loans.merge_positions(rows)
    assert len(merged) == 1
    assert merged["price"].iloc[0] == pytest.approx(100 * 392 / 400)
    assert merged["non_accrual"].iloc[0]


def test_what_cannot_be_valued_is_left_out():
    base = {"date": pd.Timestamp("2026-06-30"), "section": "First Lien Debt", "reference": "SOFR", "currency": "USD",
            "par": 10.0, "fair_value": 10.0, "maturity": pd.Timestamp("2029-01-01"), "spread": 0.05, "floor": 0.01}
    variants = [{}, {"section": "Second Lien Debt"}, {"currency": "GBP"}, {"reference": ""}, {"par": 0.0},
                {"fair_value": -0.1}, {"maturity": pd.Timestamp("2026-06-30")}, {"floor": float("nan")}]
    frame = pd.DataFrame([{**base, **v} for v in variants])
    kept = loans.first_lien(frame)
    assert list(kept.index) == [0]
