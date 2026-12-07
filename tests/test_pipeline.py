import numpy as np
import pandas as pd
import pytest

from private_credit import pipeline
from private_credit import valuation as val
from private_credit.data import Dataset

from conftest import LOANS, flat_market, fund_table, moving_market, schedule


def test_calibration_reprices_every_loan_to_its_mark():
    market = moving_market()
    q = pipeline.calibrate_quarter("2025-09-30", schedule("2025-09-30", LOANS), market)
    p = q.performing
    assert len(p) == len(LOANS) and q.held.empty
    back = val.prices(val.Book.from_frame(p), q.market, p["dm0"].to_numpy())
    assert back == pytest.approx(p["price"].to_numpy(), abs=1e-8)
    assert (p["duration0"] > 0).all()


def test_non_accrual_and_short_loans_are_held_at_their_marks():
    loans = [*LOANS, {"issuer": "Short Co.", "spread": 0.05, "maturity": "2025-11-15", "par": 5e6, "price": 99.5},
             {**LOANS[0], "issuer": "Late Co.", "non_accrual": True, "price": 60.0}]
    q = pipeline.calibrate_quarter("2025-09-30", schedule("2025-09-30", loans), moving_market())
    assert sorted(q.held["issuer"]) == ["Late Co.", "Short Co."]
    assert len(q.performing) == len(LOANS)


def test_nothing_moves_on_the_same_day():
    market = moving_market()
    q = pipeline.calibrate_quarter("2025-09-30", schedule("2025-09-30", LOANS), market)
    r = pipeline.roll(q, market, "2025-09-30")
    assert r[["carry", "rates", "spread_effect"]].abs().max().max() < 1e-9


def test_wider_spreads_lower_prices_and_time_pulls_to_par():
    market = moving_market()  # spreads jump in early April 2025
    q = pipeline.calibrate_quarter("2025-03-31", schedule("2025-03-31", LOANS), market)
    r = pipeline.roll(q, market, "2025-04-08").set_index("issuer")
    assert (r["spread_effect"] < 0).all()
    flat = flat_market("2025-01-02", "2025-12-31")
    qf = pipeline.calibrate_quarter("2025-03-31", schedule("2025-03-31", LOANS), flat)
    rf = pipeline.roll(qf, flat, "2025-06-30").set_index("issuer")
    assert rf.loc["Delta Services, Inc.", "carry"] > 0  # bought at 88, pulls toward par
    assert rf.loc["Gamma Logistics Corp.", "carry"] < 0  # above par, pulls down
    assert rf["spread_effect"].abs().max() < 1e-9


def next_quarter(q0, market, date, beta):
    """BXSL's marks at the next quarter end, made to pass on exactly `beta`
    of the spread move."""
    r = pipeline.roll(q0, market, date)
    prices = dict(zip(r["issuer"], r["price_rates"] + beta * r["spread_effect"]))
    return schedule(date, [{**loan, "price": prices[loan["issuer"]]} for loan in LOANS])


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_the_backtest_finds_the_pass_through(beta):
    market = moving_market()
    q0 = pipeline.calibrate_quarter("2025-03-31", schedule("2025-03-31", LOANS), market)
    s1 = next_quarter(q0, market, "2025-06-30", beta)
    q1 = pipeline.calibrate_quarter("2025-06-30", s1, market)
    s2 = next_quarter(q1, market, "2025-09-30", beta)
    q2 = pipeline.calibrate_quarter("2025-09-30", s2, market)
    bt = pipeline.backtest([q0, q1, q2], market)
    assert bt.beta == pytest.approx(beta, abs=1e-9)
    assert len(bt.quarters) == 2
    assert bt.quarters["loan_specific"].abs().max() < 1e-9
    assert bt.quarters["loans"].tolist() == [len(LOANS)] * 2
    assert bt.quarters["matched_share"].tolist() == pytest.approx([1.0, 1.0])


def test_beta_is_held_between_zero_and_one():
    frame = pd.DataFrame({"quarter": "q", "par": 1.0, "spread_effect": [1.0, -2.0], "carry": 0.0, "rates": 0.0})
    assert pipeline.fit_beta(frame.assign(actual=-frame["spread_effect"])) == 0.0
    assert pipeline.fit_beta(frame.assign(actual=2 * frame["spread_effect"])) == 1.0


def test_quarters_too_far_apart_are_not_compared():
    market = moving_market()
    q0 = pipeline.calibrate_quarter("2024-12-31", schedule("2024-12-31", LOANS), market)
    q1 = pipeline.calibrate_quarter("2025-06-30", schedule("2025-06-30", LOANS), market)
    assert pipeline.backtest([q0, q1], market).quarters.empty


def test_repaid_and_amended_loans_drop_out():
    market = moving_market()
    q0 = pipeline.calibrate_quarter("2025-03-31", schedule("2025-03-31", LOANS), market)
    later = [LOANS[0], {**LOANS[1], "spread": 0.06}, LOANS[2]]  # Beta amended, Delta repaid
    q1 = pipeline.calibrate_quarter("2025-06-30", schedule("2025-06-30", later), market)
    bt = pipeline.backtest([q0, q1], market)
    assert sorted(bt.loans["issuer"]) == ["Alpha Software, Inc.", "Gamma Logistics Corp."]
    assert bt.quarters["matched_share"].iloc[0] == pytest.approx((99.0 + 0.4 * 100.25) / (99.0 + 0.6 * 96.5 + 0.4 * 100.25 + 0.25 * 88.0))


def test_a_full_run():
    market = moving_market()
    dates = ["2025-03-31", "2025-06-30", "2025-09-30"]
    data = Dataset(market, {pd.Timestamp(d): schedule(d, LOANS) for d in dates}, fund_table(dates))
    r = pipeline.run(data)
    lv = r.live
    assert lv.start == pd.Timestamp("2025-09-30") and lv.end == market.index[-1]
    assert lv.path.iloc[0]["full"] == pytest.approx(np.average([l["price"] for l in LOANS], weights=[l["par"] for l in LOANS]))
    assert lv.shares == pytest.approx(5e9 / 25.0)
    assert len(r.level3) == 3 and r.level3["bxsl_average"].tolist() == [0.1] * 3
    # marks that never move: the fitted beta is zero
    assert r.backtest.beta == 0.0
