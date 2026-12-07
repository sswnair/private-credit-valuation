"""Reads a BDC's schedule of investments from the inline XBRL in its 10-Q or
10-K.

A business development company lists every investment it holds in its
schedule of investments, with the terms, the cost and the fair value at the
quarter end. BDCs have filed their financial statements in inline XBRL since
2022 (SEC, Securities Offering Reform for Closed-End Investment Companies,
2020), so each position's numbers are tagged in the filing itself. Each
position has its own context, named by a member of
us-gaap:InvestmentIdentifierAxis, and these facts:

    par              us-gaap:InvestmentOwnedBalancePrincipalAmount
    shares           us-gaap:InvestmentOwnedBalanceShares
    cost             us-gaap:InvestmentOwnedAtCost
    fair_value       us-gaap:InvestmentOwnedAtFairValue
    spread           us-gaap:InvestmentBasisSpreadVariableRate
    rate             us-gaap:InvestmentInterestRate, all in, on the date
    pik_rate         us-gaap:InvestmentInterestRatePaidInKind
    floor            us-gaap:InvestmentInterestRateFloor
    net_assets_share us-gaap:InvestmentOwnedPercentOfNetAssets

Values are as filed. Amounts are in dollars (the tables are in thousands and
the tags carry scale 3) and rates are decimals (the tags carry scale -2).

The terms that are not tagged are read from the same table row: the
reference rate ("SOFR +"), the acquisition and maturity dates, the currency
and the footnote numbers. The section (first lien debt, second lien debt,
equity) and the industry come from the header rows above the position.

Footnotes are matched by their wording, which is Blackstone Secured Lending
Fund's (BXSL). Another BDC words them differently and would need its own
patterns in FOOTNOTE_RULES:

    floor        "(9) The interest rate floor on these investments as of
                 September 30, 2026 was 0.50%", and "There are no interest
                 rate floors on these investments"
    non_accrual  "(17) Loan was on non-accrual status as of ..."
    unfunded     "(7) Position or portion thereof is an unfunded commitment"
    last_out     "(18) These loans are "last-out" portions of loans"

The floor and non-accrual footnotes carry the schedule's date, so the
current quarter and the prior year end in the same filing are read apart.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
import xml.etree.ElementTree as ET

import pandas as pd

IX = "{http://www.xbrl.org/2013/inlineXBRL}"
XBRLI = "{http://www.xbrl.org/2003/instance}"
XHTML = "{http://www.w3.org/1999/xhtml}"
IDENTIFIER_AXIS = "us-gaap:InvestmentIdentifierAxis"

FACTS = {
    "us-gaap:InvestmentOwnedBalancePrincipalAmount": "par",
    "us-gaap:InvestmentOwnedBalanceShares": "shares",
    "us-gaap:InvestmentOwnedAtCost": "cost",
    "us-gaap:InvestmentOwnedAtFairValue": "fair_value",
    "us-gaap:InvestmentBasisSpreadVariableRate": "spread",
    "us-gaap:InvestmentInterestRate": "rate",
    "us-gaap:InvestmentInterestRatePaidInKind": "pik_rate",
    "us-gaap:InvestmentInterestRateFloor": "floor",
    "us-gaap:InvestmentOwnedPercentOfNetAssets": "net_assets_share",
}

COLUMNS = [
    "date", "position", "issuer", "section", "control", "industry", "footnotes", "reference", "currency",
    "spread", "rate", "pik_rate", "floor", "acquired", "maturity", "par", "shares", "cost", "fair_value",
    "net_assets_share", "non_accrual", "unfunded", "last_out",
]
FUND_COLUMNS = ["date", "net_assets", "nav_per_share", "fair_value", "l3_yield_min", "l3_yield_max", "l3_yield_average"]

CURRENCIES = {"USD", "EUR", "GBP", "CAD", "AUD", "NZD", "CHF", "SEK", "NOK", "DKK", "JPY"}
TOP_SECTIONS = {
    "First Lien Debt", "Second Lien Debt", "Unsecured Debt", "Subordinated Debt",
    "Structured Finance Obligations", "Equity and other", "Equity Investments", "Cash and Cash Equivalents",
}

DATE_WORDS = r"([A-Z][a-z]+ \d{1,2}, \d{4})"
FOOTNOTE_RULES = {
    "no_floor": re.compile(r"\((\d+)\)\s*There are no interest rate floors on these investments"),
    "floor": re.compile(r"\((\d+)\)\s*The interest rate floor on these investments as of " + DATE_WORDS + r" was ([\d.]+)\s*%"),
    "non_accrual": re.compile(r"\((\d+)\)\s*Loan was on non-accrual status as of " + DATE_WORDS),
    "unfunded": re.compile(r"\((\d+)\)\s*Position or portion thereof is an unfunded commitment"),
    "last_out": re.compile(r"\((\d+)\)\s*These loans are \W?last-out\W? portions"),
}

FOOTNOTE_CELL = re.compile(r"^(\(\d+\))+$")
REFERENCE_CELL = re.compile(r"^([A-Z][A-Za-z]*)\s*\+$")
DATE_CELL = re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")


def text_of(element) -> str:
    """The element's text with runs of whitespace collapsed."""
    return " ".join("".join(element.itertext()).split())


def fact_value(element) -> float:
    """The number an ix:nonFraction stands for: the shown text read by its
    format, times 10 to the power of its scale, negated if sign is "-".
    A dash, or the fixed-zero format, is zero."""
    shown = text_of(element)
    fmt = element.get("format") or ""
    if fmt.endswith("fixed-zero") or shown in {"", "-", "—", "–"}:
        value = 0.0
    elif "comma-decimal" in fmt or "numcommadecimal" in fmt:
        value = float(shown.replace(".", "").replace(" ", "").replace(",", "."))
    else:
        value = float(shown.replace(",", "").replace(" ", ""))
    value *= 10.0 ** int(element.get("scale") or 0)
    return -value if element.get("sign") == "-" else value


def contexts(root) -> dict[str, tuple[pd.Timestamp, dict[str, str]]]:
    """Every context: its date (the instant, or the end of a period) and its
    dimensions, {axis: member}. A typed member gives its text."""
    found = {}
    for context in root.iter(XBRLI + "context"):
        when = context.find(f".//{XBRLI}instant")
        if when is None:
            when = context.find(f".//{XBRLI}endDate")
        dims = {}
        for member in context.iter():
            if member.tag.endswith("}explicitMember") or member.tag.endswith("}typedMember"):
                dims[member.get("dimension")] = text_of(member)
        found[context.get("id")] = (pd.Timestamp(when.text.strip()), dims)
    return found


@dataclasses.dataclass
class Footnotes:
    """What the schedule's footnote numbers mean. Floors and non-accrual are
    keyed by (date, number); the others by number."""

    floors: dict[tuple[pd.Timestamp | None, int], float]
    non_accrual: set[tuple[pd.Timestamp, int]]
    unfunded: set[int]
    last_out: set[int]

    def floor(self, date: pd.Timestamp, numbers: list[int]) -> float:
        for n in numbers:
            for key in ((date, n), (None, n)):
                if key in self.floors:
                    return self.floors[key]
        return float("nan")


def read_footnotes(text: str) -> Footnotes:
    floors: dict[tuple[pd.Timestamp | None, int], float] = {}
    for m in FOOTNOTE_RULES["no_floor"].finditer(text):
        floors[(None, int(m.group(1)))] = 0.0
    for m in FOOTNOTE_RULES["floor"].finditer(text):
        floors[(pd.Timestamp(m.group(2)), int(m.group(1)))] = float(m.group(3)) / 100
    return Footnotes(
        floors=floors,
        non_accrual={(pd.Timestamp(m.group(2)), int(m.group(1))) for m in FOOTNOTE_RULES["non_accrual"].finditer(text)},
        unfunded={int(m.group(1)) for m in FOOTNOTE_RULES["unfunded"].finditer(text)},
        last_out={int(m.group(1)) for m in FOOTNOTE_RULES["last_out"].finditer(text)},
    )


def _header(label: str) -> tuple[str, str] | None:
    """(section, control) for a section header such as "First Lien Debt -
    non-controlled/non-affiliated", or None for an industry header."""
    section, _, control = label.partition(" - ")
    if "controlled" in control or label in TOP_SECTIONS:
        return section.strip(), control.strip()
    return None


def _position(row, ctx) -> tuple[pd.Timestamp, str, dict[str, float]] | None:
    """The tagged facts of an investment row, or None for any other row."""
    facts, key = {}, None
    for element in row.iter(IX + "nonFraction"):
        field = FACTS.get(element.get("name"))
        if field is None:
            continue
        date, dims = ctx[element.get("contextRef")]
        if set(dims) == {IDENTIFIER_AXIS}:
            facts[field] = fact_value(element)
            key = (date, dims[IDENTIFIER_AXIS])
    if key is None or "fair_value" not in facts:
        return None
    return key[0], key[1], facts


def read_schedule(root, ctx, notes: Footnotes) -> pd.DataFrame:
    """One row per position in every schedule of investments in the filing."""
    section = control = industry = ""
    records = []
    for row in root.iter(XHTML + "tr"):
        cells = [text_of(c) for c in row if c.tag in (XHTML + "td", XHTML + "th")]
        cells = [c for c in cells if c]
        found = _position(row, ctx)
        if found is None:
            if len(cells) == 1 and not any(ch.isdigit() for ch in cells[0]):
                label = re.sub(r"\s*\(continued\)$", "", cells[0])
                header = _header(label)
                if header is not None:
                    (section, control), industry = header, ""
                else:
                    industry = label
            continue
        date, position, facts = found
        numbers = [int(n) for n in re.findall(r"\d+", next((c for c in cells if FOOTNOTE_CELL.match(c)), ""))]
        reference = next((m.group(1) for c in cells if (m := REFERENCE_CELL.match(c))), "")
        dates = [pd.Timestamp(c) for c in cells if DATE_CELL.match(c)]
        has_par = "par" in facts
        if len(dates) >= 2:
            acquired, maturity = dates[0], dates[1]
        elif dates:
            acquired, maturity = (pd.NaT, dates[0]) if has_par else (dates[0], pd.NaT)
        else:
            acquired = maturity = pd.NaT
        floor = facts.get("floor", notes.floor(date, numbers))
        records.append({
            "date": date,
            "position": position,
            "issuer": cells[0],
            "section": section,
            "control": control,
            "industry": industry,
            "footnotes": " ".join(str(n) for n in numbers),
            "reference": reference,
            "currency": next((c for c in cells if c in CURRENCIES), "USD"),
            "spread": facts.get("spread", float("nan")),
            "rate": facts.get("rate", facts.get("pik_rate", float("nan"))),
            "pik_rate": facts.get("pik_rate", 0.0),
            "floor": floor,
            "acquired": acquired,
            "maturity": maturity,
            "par": facts.get("par", float("nan")),
            "shares": facts.get("shares", float("nan")),
            "cost": facts.get("cost", float("nan")),
            "fair_value": facts["fair_value"],
            "net_assets_share": facts.get("net_assets_share", float("nan")),
            "non_accrual": any((date, n) in notes.non_accrual for n in numbers),
            "unfunded": any(n in notes.unfunded for n in numbers),
            "last_out": any(n in notes.last_out for n in numbers),
        })
    return pd.DataFrame(records, columns=COLUMNS)


def read_fund(root, ctx) -> pd.DataFrame:
    """Fund-level figures at each balance sheet date: net assets, NAV per
    share, total investments at fair value, and the range of discount rates
    the BDC used for first lien loans valued by yield analysis (its Level 3
    inputs table)."""
    rows: dict[pd.Timestamp, dict[str, float]] = {}
    plain = {
        "us-gaap:AssetsNet": "net_assets",
        "us-gaap:StockholdersEquity": "net_assets",
        "us-gaap:NetAssetValuePerShare": "nav_per_share",
        "us-gaap:InvestmentOwnedAtFairValue": "fair_value",
    }
    ranges = {"MinimumMember": "l3_yield_min", "MaximumMember": "l3_yield_max", "WeightedAverageMember": "l3_yield_average"}
    for element in root.iter(IX + "nonFraction"):
        name = element.get("name")
        date, dims = ctx[element.get("contextRef")]
        if name in plain and not dims:
            rows.setdefault(date, {}).setdefault(plain[name], fact_value(element))
        elif name == "us-gaap:InvestmentCompanyInvestmentOwnedFairValueMeasurementInput":
            member = {axis.split(":")[-1]: value.split(":")[-1] for axis, value in dims.items()}
            if (member.get("FinancialInstrumentAxis") == "DebtSecuritiesFirstLienMember"
                    and member.get("MeasurementInputTypeAxis") == "MeasurementInputDiscountRateMember"
                    and member.get("ValuationTechniqueAxis") == "ValuationYieldAnalysisApproachMember"
                    and member.get("RangeAxis") in ranges):
                rows.setdefault(date, {})[ranges[member["RangeAxis"]]] = fact_value(element)
    frame = pd.DataFrame([{"date": d, **v} for d, v in sorted(rows.items())])
    frame = frame.reindex(columns=FUND_COLUMNS)
    return frame.dropna(subset=["nav_per_share"]).reset_index(drop=True)


@dataclasses.dataclass
class Filing:
    schedule: pd.DataFrame
    fund: pd.DataFrame


def parse_filing(source) -> Filing:
    """A 10-Q or 10-K in inline XBRL (bytes, text or a path)."""
    if isinstance(source, (str, pathlib.Path)) and not str(source).lstrip().startswith("<"):
        root = ET.parse(source).getroot()
    else:
        root = ET.fromstring(source)
    ctx = contexts(root)
    notes = read_footnotes(" ".join(" ".join(root.itertext()).split()))
    return Filing(read_schedule(root, ctx, notes), read_fund(root, ctx))


def write_schedules(filings: list[Filing], folder: pathlib.Path) -> list[pathlib.Path]:
    """One CSV per quarter end, plus fund.csv.

    A filing's own quarter end is the latest date in its schedule. A 10-Q
    also repeats the prior year end; that copy is used only when no filing
    given has the year end as its own, and then from the first filing given
    that has it. Dates before the earliest own quarter end are dropped.
    Fund figures for a date are taken from the filing whose own date it is,
    with gaps filled from the others."""
    own = {filing.schedule["date"].max(): filing for filing in filings}
    start = min(own)
    schedules: dict[pd.Timestamp, pd.DataFrame] = {}
    for filing in filings:
        for date, part in filing.schedule.groupby("date"):
            if date >= start and (own.get(date) is filing or (date not in own and date not in schedules)):
                schedules[date] = part
    funds = [f.fund.assign(priority=f.fund["date"].map(lambda d, f=f: 0 if own.get(d) is f else 1)) for f in filings]
    fund = pd.concat(funds).sort_values(["date", "priority"]).groupby("date").first().reset_index()
    fund = fund[fund["date"].isin(list(schedules))].reindex(columns=FUND_COLUMNS)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for date, part in sorted(schedules.items()):
        path = folder / f"{date:%Y-%m-%d}.csv"
        part.to_csv(path, index=False, date_format="%Y-%m-%d")
        written.append(path)
    fund.to_csv(folder / "fund.csv", index=False, date_format="%Y-%m-%d")
    written.append(folder / "fund.csv")
    return written


def read_schedule_csv(path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"footnotes": str, "reference": str}, keep_default_na=False, na_values=[""])
    for col in ("date", "acquired", "maturity"):
        frame[col] = pd.to_datetime(frame[col])
    for col in ("non_accrual", "unfunded", "last_out"):
        frame[col] = frame[col].astype(str).str.lower().eq("true")
    frame["footnotes"] = frame["footnotes"].fillna("")
    frame["reference"] = frame["reference"].fillna("")
    return frame


def read_fund_csv(path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame
