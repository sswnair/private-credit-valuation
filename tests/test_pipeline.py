import dataclasses

import numpy as np
import pandas as pd
import pytest

from private_credit import pipeline as pl
from private_credit.data import Dataset, load_book

from conftest import flat_market, moving_market


@pytest.fixture(scope="module")
def results():
    loans, borrowers = load_book()
    return pl.run(Dataset(moving_market(), loans, borrowers), beta=1.0)


def test_bridge_lines_add_up_to_the_total_return(results):
    b = results.bridge
    assert np.allclose(b[pl.BRIDGE_LINES].sum(axis=1), b["total"], atol=1e-9)
    assert np.allclose(b["total"], b["end"] + b["interest"] + b["principal"] - b["start"], atol=1e-9)


def test_fund_lines_add_up_too(results):
    f = results.fund
    assert np.allclose(f[pl.BRIDGE_LINES].sum(axis=1), f["total"], atol=1e-9)


def test_nothing_moves_when_the_market_and_the_borrower_stand_still():
    loans, borrowers = load_book()
    loans = loans[loans["loan_id"] == "L03"]
    flat = borrowers[borrowers["loan_id"] == "L03"].copy()
    flat["ebitda"], flat["net_debt"] = 46.0, 245.0
    r = pl.run(Dataset(flat_market(), loans, flat), beta=1.0)
    b = r.bridge
    for line in ("base_rates", "market_spreads", "credit", "impairment", "repayments"):
        assert np.allclose(b[line], 0.0, atol=1e-9), line


def test_beta_zero_ignores_market_spreads_while_the_credit_stands_still():
    loans, borrowers = load_book()
    loans = loans[loans["loan_id"] == "L03"]
    flat = borrowers[borrowers["loan_id"] == "L03"].copy()
    flat["ebitda"], flat["net_debt"] = 46.0, 245.0
    market = moving_market()
    market["SOFR"] = market["SOFR90DAYAVG"] = 5.0
    r = pl.run(Dataset(market, loans, flat), beta=0.0)
    assert np.allclose(r.bridge["market_spreads"], 0.0, atol=1e-9)
    assert np.allclose(r.bridge["credit"], 0.0, atol=1e-9)


def test_the_impaired_loan_goes_on_non_accrual(results):
    fernhill = results.marks[results.marks["loan_id"] == "L06"].set_index("quarter")
    first_bad = fernhill.index[fernhill["impaired"]][0]
    assert first_bad == pd.Timestamp("2025-09-30")
    paid = results.cash[(results.cash["loan_id"] == "L06") & (results.cash["date"] >= first_bad)]
    assert paid["missed"].all() and (paid["interest"] == 0).all()
    assert fernhill.loc[first_bad, "price"] < 100 * fernhill.loc[first_bad, "ev_coverage"]


def test_the_repaid_loan_leaves_the_book(results):
    assert results.marks.loc[results.marks["loan_id"] == "L01", "quarter"].max() == pd.Timestamp("2025-06-30")
    repaid = results.cash[(results.cash["loan_id"] == "L01") & results.cash["repaid"]]
    assert len(repaid) == 1 and repaid["date"].iloc[0] == pd.Timestamp("2025-09-15")
    row = results.bridge[(results.bridge["loan_id"] == "L01") & (results.bridge["quarter"] == pd.Timestamp("2025-09-30"))].iloc[0]
    assert row["end"] == 0 and row["repayments"] == pytest.approx(row["principal"] - row["start"])


def test_a_loan_bought_in_the_quarter_starts_from_its_price(results):
    row = results.bridge[(results.bridge["loan_id"] == "L11") & (results.bridge["quarter"] == pd.Timestamp("2025-06-30"))].iloc[0]
    assert row["bought"]
    assert row["start"] == pytest.approx(0.985 * 20)


def test_xirr_worked_by_hand():
    assert pl.xirr(pd.to_datetime(["2024-01-01", "2024-12-31"]), [-100, 110]) == pytest.approx(0.10, abs=1e-12)
    with pytest.raises(ValueError):
        pl.xirr(pd.to_datetime(["2024-01-01", "2024-12-31"]), [100, 110])


def test_modified_dietz_worked_by_hand():
    # 100 at the start, 50 more invested half way through, worth 160 at the end:
    # gain 10 on average capital 100 + 50 * 0.5 = 125.
    t0, t1 = pd.Timestamp("2024-03-31"), pd.Timestamp("2024-06-30")
    mid = t0 + (t1 - t0) / 2
    assert pl.modified_dietz(100.0, 160.0, [(mid, 50.0)], t0, t1) == pytest.approx(10 / (100 + 50 * ((t1 - mid).days / 91)))


def test_stress_finds_the_widest_spread_day(results):
    q2 = results.stress.set_index("quarter").loc[pd.Timestamp("2025-06-30")]
    assert q2["day"] == pd.Timestamp("2025-04-08")
    assert q2["widest_change"] < q2["end_change"] < 0.01


def test_valuation_dates_run_from_the_quarter_before_the_first_loan(results):
    assert results.quarters[0] == pd.Timestamp("2023-12-31")
    assert results.quarters[-1] == pd.Timestamp("2026-09-30")


def test_level3_and_sensitivity(results):
    level3 = results.level3.set_index("input")
    assert level3.loc["EBITDA multiple", "loans"] == 1
    assert level3.loc["Discount rate", "low"] <= level3.loc["Discount rate", "average"] <= level3.loc["Discount rate", "high"]
    s = results.sensitivity
    assert (s["dm_up"] <= 1e-9).all() and (s["dm_down"] >= -1e-9).all()


def test_fund_irr_sits_between_the_best_and_worst_loans(results):
    irr = results.loans["irr"]
    assert irr.min() < results.fund_irr < irr.max()


def test_smoothing_table(results):
    loans, borrowers = load_book()
    smooth = pl.smoothing(Dataset(moving_market(), loans, borrowers), (1.0, 0.0), base=results)
    one, zero = smooth.set_index("beta").loc[1.0], smooth.set_index("beta").loc[0.0]
    assert one["worst_day_change"] < zero["worst_day_change"]
    assert one["irr"] == pytest.approx(results.fund_irr)


def test_a_loan_impaired_at_entry_is_refused():
    loans, borrowers = load_book()
    loans = loans[loans["loan_id"] == "L03"].copy()
    loans["ev_multiple"] = 3.0
    with pytest.raises(ValueError, match="impaired at entry"):
        pl.run(Dataset(moving_market(), loans, borrowers[borrowers["loan_id"] == "L03"]))


def test_state_is_none_after_repayment(results):
    lr = results.runs["L01"]
    assert lr.state("2025-12-31") is None
    assert dataclasses.asdict(lr.state("2025-06-30"))["outstanding"] == pytest.approx(0.985)
