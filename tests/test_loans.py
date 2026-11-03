import pandas as pd
import pytest

from private_credit.loans import Loan, outstanding_on, parse_calls, payments, period_start


def make_loan(**changes) -> Loan:
    terms = dict(
        loan_id="T1", borrower="Test Co", sector="Software", facility=100.0, hold=10.0, senior_ahead=0.0,
        entry_date=pd.Timestamp("2024-02-15"), entry_price=99.0, spread=0.0575, floor=0.0075,
        maturity=pd.Timestamp("2030-02-15"), amort=0.01, calls=parse_calls("2024-02-15:102;2025-02-15:101;2026-02-15:100"),
        ev_multiple=10.0,
    )
    terms.update(changes)
    return Loan(**terms)


def sofr_average(level: float = 5.3) -> pd.Series:
    days = pd.bdate_range("2023-10-02", "2031-01-01")
    return pd.Series(level, index=days, name="SOFR90DAYAVG")


def never(date, outstanding):
    return False


def test_call_schedule_is_parsed_in_date_order():
    calls = parse_calls("2025-02-15:101; 2024-02-15:102")
    assert calls == ((pd.Timestamp("2024-02-15"), 102.0), (pd.Timestamp("2025-02-15"), 101.0))
    assert parse_calls("") == ()
    assert parse_calls(None) == ()
    with pytest.raises(ValueError):
        parse_calls("2025-02-15")


def test_call_price_steps_down_and_none_before_the_first_date():
    loan = make_loan(calls=parse_calls("2025-02-15:102;2026-02-15:101;2027-02-15:100"))
    assert loan.call_price("2024-12-31") is None
    assert loan.call_price("2025-02-15") == 102
    assert loan.call_price("2026-06-30") == 101
    assert loan.call_price("2029-12-31") == 100
    assert make_loan(calls=()).call_price("2024-03-01") == 100


def test_payment_dates_are_quarter_ends_then_maturity():
    loan = make_loan(maturity=pd.Timestamp("2025-01-20"))
    assert loan.payment_dates() == [pd.Timestamp(d) for d in ("2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31", "2025-01-20")]
    loan = make_loan(maturity=pd.Timestamp("2024-12-31"))
    assert loan.payment_dates()[-1] == pd.Timestamp("2024-12-31")
    assert loan.payment_dates().count(pd.Timestamp("2024-12-31")) == 1


def test_first_coupon_worked_by_hand():
    # 45 days from February 15 to March 31 at 5.30% + 5.75%, actual/360,
    # and a quarter of 1% amortization.
    made = payments(make_loan(), sofr_average(5.3), never, "2024-03-31")
    assert len(made) == 1
    assert made[0].interest == pytest.approx((0.053 + 0.0575) * 45 / 360, rel=1e-12)
    assert made[0].principal == pytest.approx(0.0025)
    assert made[0].outstanding == pytest.approx(0.9975)


def test_floor_applies_when_sofr_is_below_it():
    made = payments(make_loan(), sofr_average(0.5), never, "2024-06-30")
    assert made[1].interest == pytest.approx(0.9975 * (0.0075 + 0.0575) * 91 / 360, rel=1e-12)


def test_payments_stop_while_the_loan_is_impaired():
    def from_june(date, outstanding):
        return date >= pd.Timestamp("2024-06-30")

    made = payments(make_loan(), sofr_average(), from_june, "2024-12-31")
    assert [p.missed for p in made] == [False, True, True, True]
    assert all(p.interest == 0 and p.principal == 0 for p in made[1:])
    assert outstanding_on(made, "2024-12-31") == pytest.approx(0.9975)


def test_repayment_pays_accrued_interest_and_the_call_price():
    loan = make_loan(repaid_on=pd.Timestamp("2025-09-15"), repaid_price=101.0)
    made = payments(loan, sofr_average(4.3), never, "2026-03-31")
    last = made[-1]
    assert last.repaid and last.date == pd.Timestamp("2025-09-15")
    left = 1 - 6 * 0.0025
    assert last.principal == pytest.approx(left * 1.01)
    assert last.interest == pytest.approx(left * (0.043 + 0.0575) * 77 / 360)
    assert outstanding_on(made, "2025-09-30") == 0


def test_maturity_repays_whatever_is_left():
    loan = make_loan(maturity=pd.Timestamp("2024-12-31"))
    made = payments(loan, sofr_average(), never, "2025-06-30")
    assert made[-1].principal == pytest.approx(1 - 3 * 0.0025)
    assert made[-1].outstanding == 0


def test_period_start_is_the_last_payment_date():
    loan = make_loan()
    assert period_start(loan, "2024-03-01") == pd.Timestamp("2024-02-15")
    assert period_start(loan, "2024-05-10") == pd.Timestamp("2024-03-31")
    assert period_start(loan, "2024-06-30") == pd.Timestamp("2024-06-30")
