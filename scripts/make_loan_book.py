"""Writes the made-up loan book in data/loan-book.

Twelve loans to made-up, sponsor-backed US companies, the kind a direct
lending fund holds: first lien, floating rate over SOFR, bought at a small
discount, with call protection and 1% a year amortization. Each borrower has
a story told by its EBITDA and net debt, given here at a few quarter ends and
filled in on a straight line between them.

    python scripts/make_loan_book.py
"""

from __future__ import annotations

import pathlib

import pandas as pd

OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "loan-book"
LAST_QUARTER = "2026-09-30"

# calls: call prices for the first years after entry, then par.
# ebitda and net_debt: LTM EBITDA and net debt in $m at chosen quarter ends.
BOOK = [
    dict(loan_id="L01", borrower="Alder Analytics", sector="Software", facility=400, hold=30, senior_ahead=0,
         entry="2024-02-15", price=98.5, spread=575, floor=0.75, years=6, calls=(102, 101), ev_multiple=12.0,
         repaid=("2025-09-15", 101.0),
         ebitda={"2023-12-31": 72, "2024-12-31": 84, "2025-09-30": 95},
         net_debt={"2023-12-31": 396, "2025-09-30": 385}),
    dict(loan_id="L02", borrower="Birchwood Dental Partners", sector="Healthcare services", facility=300, hold=25, senior_ahead=0,
         entry="2024-01-10", price=99.0, spread=600, floor=1.00, years=6, calls=(102, 101), ev_multiple=10.0,
         ebitda={"2023-12-31": 50, "2024-09-30": 49.5, "2025-12-31": 42, "2026-09-30": 40},
         net_debt={"2023-12-31": 300, "2024-09-30": 302, "2026-09-30": 312}),
    dict(loan_id="L03", borrower="Cedar Fleet Services", sector="Business services", facility=250, hold=20, senior_ahead=0,
         entry="2024-03-20", price=99.0, spread=550, floor=0.75, years=6, calls=(101,), ev_multiple=9.5,
         ebitda={"2023-12-31": 46, "2026-09-30": 54},
         net_debt={"2023-12-31": 245, "2026-09-30": 236}),
    dict(loan_id="L04", borrower="Dunmore Packaging", sector="Industrials", facility=350, hold=25, senior_ahead=0,
         entry="2024-06-12", price=98.75, spread=525, floor=0.75, years=6, calls=(102, 101), ev_multiple=9.0,
         ebitda={"2024-03-31": 66, "2024-12-31": 68, "2025-09-30": 62.5, "2026-09-30": 69},
         net_debt={"2024-03-31": 348, "2025-09-30": 352, "2026-09-30": 340}),
    dict(loan_id="L05", borrower="Elmstead Insurance Brokers", sector="Insurance services", facility=500, hold=35, senior_ahead=0,
         entry="2024-04-25", price=99.25, spread=500, floor=0.75, years=7, calls=(101,), ev_multiple=13.0,
         ebitda={"2024-03-31": 80, "2026-09-30": 112},
         net_debt={"2024-03-31": 482, "2026-09-30": 515}),
    dict(loan_id="L06", borrower="Fernhill Home Goods", sector="Consumer products", facility=250, hold=25, senior_ahead=20,
         entry="2024-07-18", price=98.5, spread=600, floor=1.00, years=6, calls=(102, 101), ev_multiple=7.0,
         ebitda={"2024-06-30": 52, "2024-12-31": 53, "2025-03-31": 50, "2025-06-30": 45, "2025-09-30": 36,
                 "2025-12-31": 30, "2026-03-31": 28, "2026-09-30": 29},
         net_debt={"2024-06-30": 255, "2025-03-31": 258, "2025-12-31": 274, "2026-09-30": 278}),
    dict(loan_id="L07", borrower="Glenwood Labs", sector="Testing and inspection", facility=300, hold=25, senior_ahead=0,
         entry="2024-09-10", price=99.0, spread=525, floor=0.75, years=6, calls=(101,), ev_multiple=11.0,
         ebitda={"2024-06-30": 55, "2026-09-30": 67},
         net_debt={"2024-06-30": 300, "2026-09-30": 290}),
    dict(loan_id="L08", borrower="Hawthorn Logistics", sector="Transportation", facility=275, hold=20, senior_ahead=0,
         entry="2024-11-14", price=99.0, spread=550, floor=0.75, years=6, calls=(102, 101), ev_multiple=8.0,
         ebitda={"2024-09-30": 50, "2025-03-31": 47, "2025-12-31": 41, "2026-09-30": 45},
         net_debt={"2024-09-30": 270, "2025-12-31": 276, "2026-09-30": 268}),
    dict(loan_id="L09", borrower="Ivy Lane Veterinary", sector="Healthcare services", facility=325, hold=25, senior_ahead=0,
         entry="2025-01-22", price=99.0, spread=525, floor=0.75, years=6, calls=(101,), ev_multiple=11.5,
         ebitda={"2024-12-31": 56, "2026-09-30": 60},
         net_debt={"2024-12-31": 325, "2026-09-30": 322}),
    dict(loan_id="L10", borrower="Juniper Payroll", sector="Software", facility=450, hold=30, senior_ahead=0,
         entry="2025-03-12", price=99.0, spread=500, floor=0.75, years=6, calls=(102, 101), ev_multiple=14.0,
         ebitda={"2024-12-31": 75, "2026-09-30": 95},
         net_debt={"2024-12-31": 440, "2026-09-30": 432}),
    dict(loan_id="L11", borrower="Kestrel Aerospace Components", sector="Aerospace and defense", facility=225, hold=20, senior_ahead=0,
         entry="2025-05-08", price=98.5, spread=550, floor=0.75, years=6, calls=(102, 101), ev_multiple=11.0,
         ebitda={"2025-03-31": 48, "2026-09-30": 60},
         net_debt={"2025-03-31": 222, "2026-09-30": 214}),
    dict(loan_id="L12", borrower="Larch Water Services", sector="Environmental services", facility=300, hold=25, senior_ahead=0,
         entry="2025-06-18", price=99.25, spread=500, floor=0.75, years=6, calls=(101,), ev_multiple=12.0,
         ebitda={"2025-03-31": 58, "2026-09-30": 65},
         net_debt={"2025-03-31": 298, "2026-09-30": 291}),
]


def call_schedule(entry: pd.Timestamp, prices: tuple[float, ...]) -> str:
    steps = [f"{entry + pd.DateOffset(years=i):%Y-%m-%d}:{p:g}" for i, p in enumerate(prices)]
    steps.append(f"{entry + pd.DateOffset(years=len(prices)):%Y-%m-%d}:100")
    return ";".join(steps)


def path(points: dict[str, float], quarters: pd.DatetimeIndex) -> pd.Series:
    """Values at the given quarter ends, on a straight line between the
    points and flat after the last one."""
    known = pd.Series(points, dtype=float)
    known.index = pd.to_datetime(known.index)
    return known.reindex(quarters.union(known.index)).interpolate(method="index").ffill().reindex(quarters)


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    loans, figures = [], []
    for spec in BOOK:
        entry = pd.Timestamp(spec["entry"])
        repaid_on, repaid_price = spec.get("repaid", (None, None))
        loans.append({
            "loan_id": spec["loan_id"], "borrower": spec["borrower"], "sector": spec["sector"],
            "facility": spec["facility"], "hold": spec["hold"], "senior_ahead": spec["senior_ahead"],
            "entry_date": f"{entry:%Y-%m-%d}", "entry_price": spec["price"], "spread_bp": spec["spread"],
            "floor_pct": spec["floor"], "maturity": f"{entry + pd.DateOffset(years=spec['years']):%Y-%m-%d}",
            "amort_pct": 1.0, "call_schedule": call_schedule(entry, spec["calls"]), "ev_multiple": spec["ev_multiple"],
            "repaid_on": repaid_on or "", "repaid_price": repaid_price if repaid_price is not None else "",
        })
        first = min(pd.Timestamp(d) for d in spec["ebitda"])
        last = pd.Timestamp(repaid_on) + pd.offsets.QuarterEnd(0) if repaid_on else pd.Timestamp(LAST_QUARTER)
        quarters = pd.date_range(first, last, freq="QE")
        ebitda, net_debt = path(spec["ebitda"], quarters), path(spec["net_debt"], quarters)
        for q in quarters:
            figures.append({"loan_id": spec["loan_id"], "quarter": f"{q:%Y-%m-%d}",
                            "ebitda": round(ebitda[q], 1), "net_debt": round(net_debt[q], 1)})
    return pd.DataFrame(loans), pd.DataFrame(figures)


def main() -> None:
    loans, figures = build()
    OUT.mkdir(parents=True, exist_ok=True)
    loans.to_csv(OUT / "loans.csv", index=False)
    figures.to_csv(OUT / "borrowers.csv", index=False)
    print(f"Wrote {len(loans)} loans and {len(figures)} quarters of borrower figures to {OUT}")


if __name__ == "__main__":
    main()
