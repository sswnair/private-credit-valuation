"""The HTML report and the CSV files behind it.

The report is one self-contained file: charts are inline SVG, styles and the
small hover script are inline, and nothing loads from the network. It shows
values worked out from the ICE BofA spreads but never the spreads themselves,
which ICE does not allow to be republished.
"""

from __future__ import annotations

import html
import json
import math
import pathlib
import re

import numpy as np
import pandas as pd

from . import valuation as val
from .pipeline import BRIDGE_LINES, BRIDGE_NAMES, DM_SHIFT, MULTIPLE_SHIFT, Results, quarter_label

W, PAD_L, PAD_R, PAD_T, PAD_B = 760, 56, 120, 16, 32
BETA_VARS = {1.0: "--s1", 0.5: "--s2", 0.0: "--s3"}


def pct(x, digits: int = 1, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    value = round(x * 100, digits) + 0.0
    return f"{value:{'+' if sign else ''}.{digits}f}%"


def num(x, digits: int = 2, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    value = round(x, digits) + 0.0
    return f"{value:{'+' if sign else ''}.{digits}f}"


def money(x, digits: int = 1, sign: bool = False) -> str:
    """Millions of dollars: 12.34 -> $12.3m, -0.5 -> -$0.5m."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    value = round(x, digits) + 0.0
    lead = "+" if sign and value > 0 else ""
    return f"{lead}{'-' if value < 0 else ''}${abs(value):,.{digits}f}m"


def bp(x, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    value = round(x * 10_000) + 0
    return f"{value:{'+' if sign else ''}d}bp"


def times(x, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "n/a"
    return f"{x:.{digits}f}x"


def esc(text) -> str:
    return html.escape(str(text))


def day(date) -> str:
    """September 30, 2026 style, without a leading zero on the day."""
    date = pd.Timestamp(date)
    return f"{date:%B} {date.day}, {date.year}"


# ---------------------------------------------------------------------------
# Charts

def _ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / count
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.ceil(lo / step) * step
    return [round(start + i * step, 10) for i in range(int((hi - start) / step + 1e-9) + 1)]


def line_chart(series: dict[str, tuple[pd.Series, str]], chart_id: str, fmt, height: int = 280, baseline=None) -> str:
    """Lines over quarter ends with a hover crosshair. series maps a label to
    (values indexed by date, color variable); all share one index."""
    index = next(iter(series.values()))[0].index
    values = {k: v.to_numpy(dtype=float) for k, (v, _) in series.items()}
    colors = {k: c for k, (_, c) in series.items()}
    all_y = np.concatenate(list(values.values()))
    lo, hi = float(np.nanmin(all_y)), float(np.nanmax(all_y))
    if baseline is not None:
        lo, hi = min(lo, baseline), max(hi, baseline)
    pad = (hi - lo) * 0.08 or 1.0
    lo, hi = lo - pad, hi + pad
    plot_w, plot_h = W - PAD_L - PAD_R, height - PAD_T - PAD_B
    n = len(index)

    def x(i):
        return PAD_L + plot_w * i / max(n - 1, 1)

    def y(v):
        return PAD_T + plot_h * (1 - (v - lo) / (hi - lo))

    parts = [f'<svg viewBox="0 0 {W} {height}" class="chart" role="img" id="{chart_id}">']
    for t in _ticks(lo, hi):
        parts.append(f'<line x1="{PAD_L}" x2="{PAD_L + plot_w}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>')
        parts.append(f'<text x="{PAD_L - 8}" y="{y(t) + 4:.1f}" class="axis" text-anchor="end">{esc(fmt(t))}</text>')
    for i, d in enumerate(index):
        if d.month == 12 or i == 0:
            parts.append(f'<text x="{x(i):.1f}" y="{height - 10}" class="axis" text-anchor="middle">{esc(f"{d:%b %Y}")}</text>')
    if baseline is not None:
        parts.append(f'<line x1="{PAD_L}" x2="{PAD_L + plot_w}" y1="{y(baseline):.1f}" y2="{y(baseline):.1f}" class="baseline"/>')
    ends = []
    for name, v in values.items():
        points = " ".join(f"{x(i):.1f},{y(val):.1f}" for i, val in enumerate(v) if not math.isnan(val))
        parts.append(f'<polyline points="{points}" class="line" style="stroke:var({colors[name]})"/>')
        ends.append([y(v[-1]), name, v[-1]])
    ends.sort()
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 14)
    # a label pushed off its line gets a leader back to the line's end
    nudged = any(yy > y(last) + 0.5 for yy, _, last in ends)
    end_x = x(n - 1)
    for yy, name, last in ends:
        parts.append(f'<circle cx="{end_x:.1f}" cy="{y(last):.1f}" r="4" class="dot" style="fill:var({colors[name]})"/>')
        if nudged:
            parts.append(f'<polyline points="{end_x + 6:.1f},{y(last):.1f} {end_x + 10:.1f},{yy:.1f} {end_x + 13:.1f},{yy:.1f}" class="leader" style="stroke:var({colors[name]})"/>')
        parts.append(f'<text x="{end_x + (16 if nudged else 8):.1f}" y="{yy + 4:.1f}" class="direct">{esc(fmt(last))}</text>')
    payload = {
        "x0": PAD_L, "w": plot_w,
        "dates": [quarter_label(d) for d in index],
        "series": [{"name": k, "color": colors[k], "values": [fmt(val) for val in v]} for k, v in values.items()],
    }
    parts.append(f'<line class="crosshair" x1="0" x2="0" y1="{PAD_T}" y2="{PAD_T + plot_h}" visibility="hidden"/>')
    parts.append(f'<rect class="hit" x="{PAD_L}" y="{PAD_T}" width="{plot_w}" height="{plot_h}" data-line=\'{esc(json.dumps(payload))}\'/>')
    parts.append("</svg>")
    return "\n".join(parts)


def legend(items: list[tuple[str, str]]) -> str:
    keys = "".join(f'<span class="key"><i style="--c:var({c})"></i>{esc(name)}</span>' for name, c in items)
    return f'<div class="legend-row">{keys}</div>'


def waterfall(steps: list[tuple[str, float]], total_label: str, chart_id: str, fmt=money) -> str:
    """Horizontal floating bars: each step starts where the last one ended,
    and a final bar shows the total."""
    left, right, row_h = 150, 90, 30
    running, spans = 0.0, []
    for name, value in steps:
        spans.append((name, running, running + value, value))
        running += value
    spans.append((total_label, 0.0, running, running))
    lo = min(0.0, *(min(a, b) for _, a, b, _ in spans))
    hi = max(0.0, *(max(a, b) for _, a, b, _ in spans))
    pad = (hi - lo) * 0.06 or 1.0
    lo, hi = lo - (pad if lo < 0 else 0), hi + pad
    plot_w = W - left - right
    height = PAD_T + row_h * len(spans) + 28

    def x(v):
        return left + plot_w * (v - lo) / (hi - lo)

    parts = [f'<svg viewBox="0 0 {W} {height}" class="chart" role="img" id="{chart_id}">']
    for t in _ticks(lo, hi, 6):
        parts.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{PAD_T}" y2="{height - 24}" class="grid"/>')
        parts.append(f'<text x="{x(t):.1f}" y="{height - 8}" class="axis" text-anchor="middle">{esc(fmt(t, 0))}</text>')
    for i, (name, a, b, value) in enumerate(spans):
        top = PAD_T + i * row_h + 6
        bar_h = row_h - 12
        x0, x1 = sorted((x(a), x(b)))
        is_total = i == len(spans) - 1
        color = "--ink-2" if is_total else ("--pos" if value >= 0 else "--neg")
        parts.append(f'<text x="{left - 10}" y="{top + bar_h / 2 + 4:.1f}" class="axis" text-anchor="end">{esc(name)}</text>')
        parts.append(f'<rect x="{x0:.1f}" y="{top}" width="{max(x1 - x0, 1.5):.1f}" height="{bar_h}" rx="3" style="fill:var({color})" data-tip="{esc(name)}: {esc(fmt(value, 2, True))}"/>')
        parts.append(f'<text x="{x1 + 6:.1f}" y="{top + bar_h / 2 + 4:.1f}" class="value">{esc(fmt(value, 1, not is_total))}</text>')
        if not is_total and i + 1 < len(spans):
            parts.append(f'<line x1="{x(b):.1f}" x2="{x(b):.1f}" y1="{top + bar_h}" y2="{top + row_h + 6}" class="step"/>')
    parts.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{PAD_T}" y2="{height - 24}" class="baseline"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def paired_bars(groups: list[str], first: list[float], second: list[float], chart_id: str, fmt) -> str:
    """Two horizontal bars per group."""
    left, right, row_h = 110, 70, 22
    values = [*first, *second]
    lo, hi = min(0.0, *values), max(0.0, *values)
    pad = (hi - lo) * 0.08 or 0.01
    lo, hi = lo - pad, hi + pad
    plot_w = W - left - right
    height = PAD_T + row_h * 2 * len(groups) + 8 * len(groups) + 28

    def x(v):
        return left + plot_w * (v - lo) / (hi - lo)

    parts = [f'<svg viewBox="0 0 {W} {height}" class="chart" role="img" id="{chart_id}">']
    for t in _ticks(lo, hi, 6):
        parts.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{PAD_T}" y2="{height - 24}" class="grid"/>')
        parts.append(f'<text x="{x(t):.1f}" y="{height - 8}" class="axis" text-anchor="middle">{esc(fmt(t))}</text>')
    for g, (name, a, b) in enumerate(zip(groups, first, second)):
        top = PAD_T + g * (2 * row_h + 8)
        parts.append(f'<text x="{left - 10}" y="{top + row_h + 4:.1f}" class="axis" text-anchor="end">{esc(name)}</text>')
        for k, (value, color, what) in enumerate(((a, "--s2", "widest day"), (b, "--s1", "quarter end"))):
            y0 = top + k * row_h + 3
            x0, x1 = sorted((x(0), x(value)))
            parts.append(f'<rect x="{x0:.1f}" y="{y0}" width="{max(x1 - x0, 1):.1f}" height="{row_h - 6}" rx="3" style="fill:var({color})" data-tip="{esc(name)}, {what}: {esc(fmt(value))}"/>')
            tx = x1 + 5 if value >= 0 else x0 - 5
            anchor = "start" if value >= 0 else "end"
            parts.append(f'<text x="{tx:.1f}" y="{y0 + row_h / 2 + 1:.1f}" class="value" text-anchor="{anchor}">{esc(fmt(value))}</text>')
    parts.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{PAD_T}" y2="{height - 24}" class="baseline"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def sparkline(prices: pd.Series, quarters: list[pd.Timestamp], lo: float, hi: float, label: str, note: str) -> str:
    """A small chart of one loan's price, on the same scale as the others."""
    w, h, pad = 220, 90, 6
    n = len(quarters)

    def x(d):
        return pad + (w - 2 * pad) * quarters.index(d) / max(n - 1, 1)

    def y(v):
        return pad + (h - 2 * pad) * (1 - (v - lo) / (hi - lo))

    points = " ".join(f"{x(d):.1f},{y(v):.1f}" for d, v in prices.items())
    last_d, last_v = prices.index[-1], prices.iloc[-1]
    tip = "; ".join(f"{quarter_label(d)} {v:.1f}" for d, v in prices.items())
    grid = "".join(
        f'<line x1="{pad}" x2="{w - pad}" y1="{y(level):.1f}" y2="{y(level):.1f}" class="grid"/>'
        f'<text x="{pad}" y="{y(level) - 3:.1f}" class="axis small">{level:g}</text>'
        for level in range(int(math.ceil(lo / 20) * 20), int(hi) + 1, 20) if level != 100
    )
    return (
        f'<figure class="spark"><figcaption><b>{esc(label)}</b><span>{esc(note)}</span></figcaption>'
        f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" data-tip="{esc(tip)}">{grid}'
        f'<line x1="{pad}" x2="{w - pad}" y1="{y(100):.1f}" y2="{y(100):.1f}" class="par"/>'
        f'<text x="{pad}" y="{y(100) - 3:.1f}" class="axis small">100</text>'
        f'<polyline points="{points}" class="line" style="stroke:var(--s1)"/>'
        f'<circle cx="{x(last_d):.1f}" cy="{y(last_v):.1f}" r="3" class="dot" style="fill:var(--s1)"/></svg></figure>'
    )


# ---------------------------------------------------------------------------
# Tables

def _is_number(text) -> bool:
    return bool(re.match(r"^[-+$]?\d", str(text))) or str(text).startswith("-$") or text == "n/a"


def table_html(frame: pd.DataFrame, formats: dict, index_label: str = "") -> str:
    """A table whose text columns are left-aligned and number columns
    right-aligned, judged by the first row."""
    first = frame.iloc[0] if len(frame) else None
    numeric = {c: first is not None and _is_number(f(first[c])) for c, f in formats.items()}
    head = f"<th>{esc(index_label)}</th>" + "".join(f'<th{"" if numeric[c] else " class=t"}>{esc(c)}</th>' for c in formats)
    body = []
    for idx, row in frame.iterrows():
        cells = [f'<th scope="row">{esc(idx)}</th>']
        for col, fmt in formats.items():
            cells.append(f'<td{"" if numeric[col] else " class=t"}>{esc(fmt(row[col]))}</td>')
        body.append(f"<tr>{''.join(cells)}</tr>")
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


# ---------------------------------------------------------------------------
# Findings

SMALL = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]


def count(n: int, start: bool = False) -> str:
    """Numbers in words: up to ten in running text, up to twenty at the start of a sentence."""
    limit = 20 if start else 10
    word = SMALL[n] if 0 <= n <= limit else str(n)
    return word.capitalize() if start else word


def joined(items: list[str]) -> str:
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def findings(r: Results, smooth: pd.DataFrame) -> list[str]:
    """Plain sentences drawn from the numbers."""
    fund, loans, last = r.fund, r.loans, r.quarters[-1]
    end = fund.iloc[-1]
    held = loans[loans["status"] != "repaid"]
    repaid = loans[loans["status"] == "repaid"]
    impaired = held[held["status"] == "non-accrual"]
    first_entry = loans["entry_date"].min()
    out = []

    loss = f", after the loss on {joined(list(impaired['borrower']))}" if len(impaired) else ""
    out.append(
        f"On {day(last)}, the {len(held)} loans still held were worth {money(end['value'])}, {num(end['price'], 1)}% of the "
        f"{money(end['par'])} owed on them. Since the first loan was made on {day(first_entry)}, the book has earned an IRR of "
        f"{pct(r.fund_irr)}{loss}."
    )

    weights = loans["hold"] * loans["entry_price"]
    premium = np.average(loans["premium"], weights=weights)
    margin = np.average(loans["dm0"], weights=weights)
    out.append(
        f"The loans were bought at discount margins averaging {pct(margin, 2)}, which is {num(premium * 100, 1)} points more than "
        f"public high yield bonds of the same implied rating paid on the same days. That gap is what the fund is paid for lending "
        f"privately, and the method keeps it fixed for the life of each loan."
    )

    lines = {k: float(fund[k].sum()) for k in BRIDGE_LINES}
    total = float(fund["total"].sum())
    moves = total - lines["income"]
    big = sorted((k for k in BRIDGE_LINES if k != "income" and abs(lines[k]) >= 0.5), key=lambda k: -abs(lines[k]))
    small = [k for k in BRIDGE_LINES if k != "income" and k not in big]
    detail = joined([f"{BRIDGE_NAMES[k].lower()} {money(lines[k], sign=True)}" for k in big]) if big else "none of the lines reached $0.5m"
    rest = f" The other lines came to less than $0.5m each." if big and small else ""
    if lines["income"] > total:
        out.append(
            f"Interest was the whole of the return and more: {money(lines['income'])}, against a total return of {money(total)}. "
            f"Changes in value took off {money(-moves)}: {detail}.{rest}"
        )
    else:
        out.append(
            f"Interest earned {money(lines['income'])} of the book's {money(total)} total return. "
            f"Changes in value added {money(moves)}: {detail}.{rest}"
        )

    sofr_from, sofr_to = fund["sofr_average"].iloc[0], end["sofr_average"]
    if abs(sofr_to - sofr_from) >= 0.0025:
        direction = "fell" if sofr_to < sofr_from else "rose"
        out.append(
            f"The 90-day average SOFR that sets the coupons {direction} from {pct(sofr_from, 2)} to {pct(sofr_to, 2)} over the period, "
            f"and the book's income yield with it, from "
            f"{pct(fund['income_yield'].iloc[0])} to {pct(end['income_yield'])} a year. Values barely moved: because the coupons float, "
            f"base rates account for {money(lines['base_rates'], 2, sign=True)} over the whole period."
        )

    for _, bad in impaired.iterrows():
        marks = r.marks[r.marks["loan_id"] == bad["loan_id"]]
        first_bad = marks[marks["impaired"]].iloc[0]
        lr = r.runs[bad["loan_id"]]
        out.append(
            f"{bad['borrower']} is the loan that went wrong. Its EBITDA fell from {money(lr.entry_state().ebitda, 0)} at entry to "
            f"{money(first_bad['ebitda'], 0)} by {day(first_bad['quarter'])}, when a sale of the business at {times(lr.loan.ev_multiple)} "
            f"EBITDA would no longer have repaid the loan. It went on non-accrual and is now valued on its recovery at "
            f"{num(bad['price'], 1)}, an IRR of {pct(bad['irr'])} on the {money(bad['entry_price'] / 100 * bad['hold'])} paid."
        )
    for _, rp in repaid.iterrows():
        out.append(
            f"{rp['borrower']} grew its EBITDA and refinanced on {day(rp['repaid_on'])}, paying {num(rp['price'], 0)} to repay the "
            f"loan early. The fund earned an IRR of {pct(rp['irr'])} on it."
        )

    capped = held[held["to"] == "call now"]
    if len(capped):
        up, down = -float(r.sensitivity["dm_up"].sum()), float(r.sensitivity["dm_down"].sum())
        out.append(
            f"{count(len(capped), start=True)} of the {len(held)} loans are worth exactly their call price: their borrowers could "
            f"refinance today for less than the loans are worth to the fund, so the value stops there. That makes the book lopsided. "
            f"A half-point rise in every discount margin would take off {money(up)}, and a half-point fall would add only {money(down)}."
        )

    if len(r.stress):
        # Quarters where the widest day was at least two points worse than the quarter end.
        missed = r.stress[r.stress["widest_change"] - r.stress["end_change"] < -0.02].sort_values("day")
        if len(missed):
            days = joined([f"{pct(-m['widest_change'], 1)} less on {day(m['day'])}" for _, m in missed.iterrows()])
            ends = joined([pct(m["end_change"], 1, sign=True) for _, m in missed.iterrows()])
            quarters = joined([quarter_label(m["quarter"]) for _, m in missed.iterrows()])
            out.append(
                f"Quarter-end marks can miss a sell-off that comes and goes inside a quarter. Valued on the day high yield spreads "
                f"were widest, the loans held would have been worth {days} than at the start of each quarter. By the ends of "
                f"{quarters} the changes were {ends}."
            )

    by_beta = smooth.set_index("beta")
    if {1.0, 0.0} <= set(by_beta.index):
        one, zero = by_beta.loc[1.0], by_beta.loc[0.0]
        out.append(
            f"How much of the market's moves the marks take on is a choice. Passing all of them on (beta 1) gives quarterly returns "
            f"an annual volatility of {pct(one['volatility'], 2)}; ignoring the market (beta 0) gives {pct(zero['volatility'], 2)}. "
            f"The worst day differs more: a fall of {pct(-one['worst_day_change'], 1)} at beta 1 against "
            f"{pct(-zero['worst_day_change'], 1)} at beta 0. The IRR hardly moves, {pct(one['irr'])} against {pct(zero['irr'])}, "
            f"so the choice changes how smooth the marks look much more than what the book earns."
        )
    return out


# ---------------------------------------------------------------------------
# The page

CSS = """
:root {
  color-scheme: light;
  --bg: #fcfcfb; --panel: #ffffff; --ink: #0b0b0b; --ink-2: #52514e; --ink-3: #7a7974;
  --rule: #e4e3df; --grid: #ecebe7;
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100;
  --pos: #1baf7a; --neg: #e34948;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --bg: #1a1a19; --panel: #222220; --ink: #f0efec; --ink-2: #c3c2b7; --ink-3: #9a998f;
    --rule: #3a3a37; --grid: #2e2e2b;
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500;
    --pos: #199e70; --neg: #e66767;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --bg: #1a1a19; --panel: #222220; --ink: #f0efec; --ink-2: #c3c2b7; --ink-3: #9a998f;
  --rule: #3a3a37; --grid: #2e2e2b;
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500;
  --pos: #199e70; --neg: #e66767;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
main { max-width: 860px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 19px; margin: 40px 0 8px; padding-top: 16px; border-top: 1px solid var(--rule); }
h3 { font-size: 15px; margin: 20px 0 6px; }
.sub { color: var(--ink-2); margin: 0 0 16px; }
.note { color: var(--ink-2); font-size: 13px; }
ol.findings li { margin-bottom: 8px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 20px 0; }
.tile { background: var(--panel); border: 1px solid var(--rule); border-radius: 8px; padding: 12px 14px; }
.tile .k { color: var(--ink-2); font-size: 13px; }
.tile .v { font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; }
.table-wrap { overflow-x: auto; margin: 8px 0 4px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: 13.5px; }
th, td { padding: 6px 8px; border-bottom: 1px solid var(--rule); text-align: right; white-space: nowrap; }
thead th { white-space: normal; vertical-align: bottom; color: var(--ink-2); font-weight: 600; }
@media (min-width: 1120px) { .table-wrap { margin-left: -100px; margin-right: -100px; } }
th:first-child, td:first-child { text-align: left; }
tbody th { font-weight: 500; }
td.t, th.t { text-align: left; }
.chart { width: 100%; height: auto; display: block; margin: 4px 0; overflow: visible; }
.chart text { font-size: 12px; }
.chart text.small { font-size: 10px; }
.chart .axis { fill: var(--ink-2); }
.chart .value, .chart .direct { fill: var(--ink); }
.chart .grid { stroke: var(--grid); stroke-width: 1; }
.chart .baseline { stroke: var(--ink-3); stroke-width: 1; }
.chart .step { stroke: var(--ink-3); stroke-width: 1; stroke-dasharray: 2 2; }
.chart .par { stroke: var(--ink-3); stroke-width: 1; stroke-dasharray: 3 3; }
.chart .line { fill: none; stroke-width: 2; stroke-linejoin: round; }
.chart .dot { stroke: var(--bg); stroke-width: 2; }
.chart .leader { fill: none; stroke-width: 1; }
.chart .crosshair { stroke: var(--ink-3); stroke-width: 1; }
.chart .hit { fill: transparent; cursor: crosshair; }
.legend-row { display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 8px 0 0; font-size: 13px; color: var(--ink-2); }
.key { display: inline-flex; align-items: center; gap: 6px; }
.key i { display: inline-block; width: 20px; height: 0; border-top: 2px solid var(--c); }
.sparks { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 12px 16px; margin: 12px 0; }
.spark { margin: 0; }
.spark figcaption { font-size: 13px; display: flex; justify-content: space-between; gap: 8px; }
.spark figcaption span { color: var(--ink-2); font-variant-numeric: tabular-nums; }
#tip { position: fixed; pointer-events: none; background: var(--panel); color: var(--ink); border: 1px solid var(--rule);
  border-radius: 6px; padding: 6px 9px; font-size: 12.5px; box-shadow: 0 2px 8px rgba(0,0,0,.12); display: none; z-index: 10;
  font-variant-numeric: tabular-nums; max-width: 340px; }
#tip .sw { display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 6px; }
code { font-size: 13px; }
"""

SCRIPT = """
(function () {
  var tip = document.getElementById('tip');
  function show(html, e) { tip.innerHTML = html; tip.style.display = 'block'; move(e); }
  function move(e) {
    var x = e.clientX + 14, y = e.clientY + 14, r = tip.getBoundingClientRect();
    if (x + r.width > window.innerWidth - 8) x = e.clientX - r.width - 14;
    if (y + r.height > window.innerHeight - 8) y = e.clientY - r.height - 14;
    tip.style.left = x + 'px'; tip.style.top = y + 'px';
  }
  function hide() { tip.style.display = 'none'; }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]; }); }
  document.querySelectorAll('[data-tip]').forEach(function (el) {
    el.addEventListener('mouseenter', function (e) { show(esc(el.getAttribute('data-tip')), e); });
    el.addEventListener('mousemove', move);
    el.addEventListener('mouseleave', hide);
  });
  document.querySelectorAll('rect.hit').forEach(function (rect) {
    var d = JSON.parse(rect.getAttribute('data-line')), svg = rect.ownerSVGElement, cross = svg.querySelector('.crosshair');
    var n = d.dates.length;
    rect.addEventListener('mousemove', function (e) {
      var pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
      var p = pt.matrixTransform(svg.getScreenCTM().inverse());
      var i = Math.max(0, Math.min(n - 1, Math.round((p.x - d.x0) / d.w * (n - 1))));
      var cx = d.x0 + d.w * i / Math.max(n - 1, 1);
      cross.setAttribute('x1', cx); cross.setAttribute('x2', cx); cross.setAttribute('visibility', 'visible');
      var rows = d.series.map(function (s) {
        return '<div><span class="sw" style="background:var(' + s.color + ')"></span>' + esc(s.name) + ': <b>' + esc(s.values[i]) + '</b></div>';
      });
      show('<div><b>' + esc(d.dates[i]) + '</b></div>' + rows.join(''), e);
    });
    rect.addEventListener('mouseleave', function () { cross.setAttribute('visibility', 'hidden'); hide(); });
  });
})();
"""


def _status(row) -> str:
    if row["status"] == "repaid":
        return f"repaid {pd.Timestamp(row['repaid_on']):%b %Y} at {row['price']:g}"
    return row["status"]


def render(r: Results, smooth: pd.DataFrame) -> str:
    fund, loans, quarters = r.fund, r.loans, r.quarters
    last = quarters[-1]
    end = fund.iloc[-1]
    held = loans[loans["status"] != "repaid"]
    qidx = pd.DatetimeIndex(fund["quarter"])

    tiles = [
        (f"Fair value, {last:%b %Y}", money(end["value"])),
        ("Percent of par", f"{num(end['price'], 1)}%"),
        ("IRR since the first loan", pct(r.fund_irr)),
        ("Loans on non-accrual", f"{int(end['non_accrual'])} of {len(held)}"),
    ]
    tile_html = "".join(f'<div class="tile"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div></div>' for k, v in tiles)
    finding_html = "".join(f"<li>{esc(t)}</li>" for t in findings(r, smooth))

    # The book quarter by quarter
    book = fund.set_index(fund["quarter"].map(quarter_label))
    book_table = _book_table(book)

    income_yield = pd.Series(fund["income_yield"].to_numpy(), index=qidx)
    sofr = pd.Series(fund["sofr_average"].to_numpy(), index=qidx)
    income_chart = line_chart(
        {"Income yield": (income_yield, "--s1"), "90-day average SOFR": (sofr, "--s2")},
        "income", lambda v: pct(v, 1), height=240,
    )

    # The bridge
    totals = [(BRIDGE_NAMES[k], float(fund[k].sum())) for k in BRIDGE_LINES]
    bridge_chart = waterfall(totals, "Total return", "bridge")
    bridge_view = fund.set_index(fund["quarter"].map(quarter_label))
    bridge_table = _bridge_table(bridge_view)

    # The loans
    loan_view = loans.set_index("borrower")
    entry_table, now_table = _entry_table(loan_view), _now_table(loan_view)
    prices = r.marks.pivot(index="quarter", columns="loan_id", values="price")
    lo = min(50.0, math.floor(prices.min().min() / 5) * 5)
    hi = max(105.0, math.ceil(prices.max().max() / 5) * 5)
    sparks = []
    for _, row in loans.iterrows():
        series = prices[row["loan_id"]].dropna()
        entry = pd.Series([row["entry_price"]], index=[pd.Timestamp(row["entry_date"]) + pd.offsets.QuarterEnd(0) - pd.offsets.QuarterEnd(1)])
        series = pd.concat([entry, series])
        series = series[~series.index.duplicated(keep="last")]
        series = series[series.index >= quarters[0]]
        note = f"repaid at {row['price']:g}" if row["status"] == "repaid" else num(row["price"], 1)
        sparks.append(sparkline(series, quarters, lo, hi, row["borrower"], note))
    spark_html = "".join(sparks)

    # Unobservable inputs and sensitivity
    level3 = r.level3.copy()
    level3_table = _level3_table(level3)
    sens = r.sensitivity
    sens_rows = pd.DataFrame({
        "Change": [f"Every discount margin {bp(DM_SHIFT, sign=True)}", f"Every discount margin {bp(-DM_SHIFT, sign=True)}"],
        "Value change": [sens["dm_up"].sum(), sens["dm_down"].sum()],
    })
    if sens["impaired"].any():
        sens_rows = pd.concat([sens_rows, pd.DataFrame({
            "Change": [f"Recovery multiples {MULTIPLE_SHIFT:+.1f}x", f"Recovery multiples {-MULTIPLE_SHIFT:+.1f}x"],
            "Value change": [sens.loc[sens["impaired"], "multiple_up"].sum(), sens.loc[sens["impaired"], "multiple_down"].sum()],
        })], ignore_index=True)
    sens_rows["Percent of fair value"] = sens_rows["Value change"] / end["value"]
    sens_table = table_html(sens_rows.set_index("Change"), {"Value change": lambda v: money(v, 2, sign=True), "Percent of fair value": lambda v: pct(v, 2, sign=True)}, "Input moved")

    # What quarter-end marks miss
    stress = r.stress
    stress_chart = paired_bars([quarter_label(q) for q in stress["quarter"]], list(stress["widest_change"]), list(stress["end_change"]), "stress", lambda v: pct(v, 1))
    returns = {f"Beta {b:g}": (pd.Series(row["returns"], index=qidx), BETA_VARS.get(b, "--s4")) for b, row in smooth.set_index("beta").iterrows()}
    smooth_chart = line_chart(returns, "smoothing", lambda v: pct(v, 1), height=260, baseline=0.0)
    smooth_view = smooth.set_index(smooth["beta"].map(lambda b: f"{b:g}"))
    smooth_table = _smooth_table(smooth_view)

    first_entry = loans["entry_date"].min()
    n_quarters = len(fund)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Private credit valuation</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>Private credit valuation</h1>
<p class="sub">{count(len(loans), start=True)} first lien loans to made-up companies, valued at {n_quarters} quarter ends from {day(quarters[1])} to
{day(last)} by the yield method, with the change in every value explained. Market inputs are real: SOFR, US Treasury yields and
ICE BofA high yield spreads from FRED.</p>

<div class="tiles">{tile_html}</div>

<h2>Findings</h2>
<ol class="findings">{finding_html}</ol>

<h2>The book, quarter by quarter</h2>
<p>Values are clean, in millions of dollars. The return is Modified Dietz on the loans held in the quarter, including the ones bought
in it. Discount margins and rates are averages weighted by value, over the loans valued by the yield method.</p>
{book_table}

<h3>Income and SOFR</h3>
{legend([("Income yield", "--s1"), ("90-day average SOFR", "--s2")])}
{income_chart}
<p class="note">Income yield is a year's interest at each quarter end's coupons, over the book's value. Loans on non-accrual earn nothing.</p>

<h2>What moved the value</h2>
<p>Every quarter, each loan is revalued one input at a time. Pull to par holds every input still and lets time pass. Then the
Treasury curve and SOFR move to the new quarter end, then the high yield index spreads, then the borrower's own credit score. A
move onto or off the recovery method is impairment. The lines add up to the total return. Summed over all {n_quarters} quarters:</p>
{bridge_chart}
{bridge_table}

<h2>The loans</h2>
<p>The implied rating comes from leverage and interest coverage, scored against the BB, single-B and CCC indices. The margin is the
discount margin. The premium is the margin at entry less the public spread for the same credit score that day: what the loan paid for
being private. Holds are the fund's share of each loan.</p>
<h3>At entry</h3>
{entry_table}
<h3>On {day(last)}</h3>
{now_table}
<p class="note">EV coverage is how many times a sale of the business would repay the facility, after any debt ranking ahead. Valued to
shows which repayment date sets the price to worst.</p>
<h3>Price of each loan, percent of par</h3>
<div class="sparks">{spark_html}</div>
<p class="note">Same scale for every loan. The dashed line is par; the first point is the price paid.</p>

<h2>Inputs nobody can observe</h2>
<p>Fair values like these are Level 3 in the accounting hierarchy: they rest on inputs that cannot be seen in a market. Funds disclose
the main ones in their financial statements in this form. Values at {day(last)}.</p>
{level3_table}
<p>How much the value depends on them:</p>
{sens_table}

<h2>What quarter-end marks miss</h2>
<p>Each pair of bars compares the book's value on the day high yield spreads were widest in the quarter with its value at the quarter
end, both against the start of the quarter. Only loans held for the whole quarter count, on the borrower figures known at its start.</p>
{stress_chart}
<div class="legend-row"><span class="key"><i style="--c:var(--s2);border-top-width:8px"></i>Widest-spread day</span>
<span class="key"><i style="--c:var(--s1);border-top-width:8px"></i>Quarter end</span></div>

<h3>How much of the market to pass on</h3>
<p>Beta is the share of a move in index spreads that goes into each discount margin. One passes on all of it; zero ignores the market
and moves margins only for changes in the borrower. The book's quarterly return under each:</p>
{legend([(f"Beta {b:g}", BETA_VARS.get(b, "--s4")) for b in smooth["beta"]])}
{smooth_chart}
{smooth_table}

<h2>Method and limits</h2>
<ul>
<li>Each loan pays SOFR plus a spread every calendar quarter end, with a floor on SOFR, 1% a year amortization and call protection.
Coupons already paid use the 90-day average SOFR on the payment date as a stand-in for SOFR compounded in arrears.</li>
<li>Coupons still to come are projected from the Treasury curve, bootstrapped from constant maturity yields and shifted so its first
month matches SOFR. SOFR swap rates would be better but are not free.</li>
<li>Cash flows are discounted at the projected SOFR plus a discount margin, set at entry so the model gives back the price paid. After
that the margin moves with the index spread for the borrower's entry credit score, times beta, plus the gap between its credit score
now and at entry.</li>
<li>The value is the lowest of holding to maturity and repaying early at the call price on any date the loan allows, since a borrower
refinances when that is cheaper.</li>
<li>A loan is impaired once a sale of the business at its EBITDA multiple, less 5% costs and any debt ranking ahead, would not repay the
facility. It then stops paying interest and is valued at that recovery, discounted for a year.</li>
<li>The loans and the borrowers' figures are made up. The market data is real. The ICE BofA spreads are not in this report or the
repository: ICE does not allow them to be republished, so each run downloads them from FRED, which keeps three years of history.</li>
</ul>

<h2>Sources</h2>
<ul>
<li>ICE BofA BB, Single-B, CCC &amp; Lower and US High Yield Index option-adjusted spreads, retrieved from FRED, Federal Reserve Bank of St. Louis.</li>
<li>Secured Overnight Financing Rate and 90-day average SOFR, Federal Reserve Bank of New York, retrieved from FRED.</li>
<li>Market yield on US Treasury securities at constant maturity, 1 month to 7 years, Board of Governors of the Federal Reserve System, retrieved from FRED.</li>
</ul>
<p class="note">Generated by private-credit-valuation. CSV files of every table sit next to this report. The first loan was made on {day(first_entry)}.</p>
</main>
<div id="tip"></div>
<script>{SCRIPT}</script>
</body>
</html>
"""


def _book_table(book: pd.DataFrame) -> str:
    view = pd.DataFrame({
        "Loans": book["loans"], "Owed": book["par"], "Fair value": book["value"], "Percent of par": book["price"],
        "Interest": book["interest"], "Return": book["return"], "Discount margin": book["dm"],
        "Discount rate": book["discount_rate"], "Non-accrual": book["non_accrual"],
    })
    return table_html(view, {
        "Loans": lambda v: f"{int(v)}",
        "Owed": lambda v: money(v),
        "Fair value": lambda v: money(v),
        "Percent of par": lambda v: num(v, 1),
        "Interest": lambda v: money(v, 2),
        "Return": lambda v: pct(v, 2),
        "Discount margin": lambda v: bp(v),
        "Discount rate": lambda v: pct(v, 2),
        "Non-accrual": lambda v: f"{int(v)}",
    }, "Quarter end")


def _bridge_table(view: pd.DataFrame) -> str:
    frame = pd.DataFrame({BRIDGE_NAMES[k]: view[k] for k in BRIDGE_LINES})
    frame["Total"] = view["total"]
    return table_html(frame, {c: (lambda v: money(v, 2, sign=True)) for c in frame.columns}, "Quarter")


def _entry_table(view: pd.DataFrame) -> str:
    frame = pd.DataFrame({
        "Sector": view["sector"],
        "Bought": view["entry_date"].map(lambda d: f"{d:%b %Y}"),
        "Hold": view["hold"],
        "Spread": view["spread"],
        "Price paid": view["entry_price"],
        "Rating": view["notch0"],
        "Leverage": view["leverage0"],
        "Coverage": view["coverage0"],
        "Margin": view["dm0"],
        "Premium": view["premium"],
    })
    return table_html(frame, {
        "Sector": str,
        "Bought": str,
        "Hold": lambda v: money(v, 0),
        "Spread": lambda v: bp(v),
        "Price paid": lambda v: num(v, 2),
        "Rating": str,
        "Leverage": lambda v: times(v),
        "Coverage": lambda v: times(v),
        "Margin": lambda v: bp(v),
        "Premium": lambda v: bp(v),
    }, "Borrower")


def valued_to(text) -> str:
    """Turns "call 2027-03-31" into "call Mar 2027" and leaves other labels as they are."""
    if not isinstance(text, str):
        return ""
    if text.startswith("call ") and text != "call now":
        return f"call {pd.Timestamp(text[5:]):%b %Y}"
    return text


def _now_table(view: pd.DataFrame) -> str:
    frame = pd.DataFrame({
        "Rating": view["notch"].fillna(""),
        "Leverage": view["leverage"],
        "Coverage": view["coverage"],
        "EV coverage": view["ev_coverage"],
        "Margin": view["dm"],
        "Price": view["price"],
        "Valued to": view["to"].map(valued_to),
        "Value": view["value"],
        "IRR": view["irr"],
        "Status": [_status(row) for _, row in view.iterrows()],
    })
    blank = lambda f: (lambda v: "" if v is None or (isinstance(v, float) and math.isnan(v)) else f(v))  # noqa: E731
    return table_html(frame, {
        "Rating": lambda v: v or "",
        "Leverage": blank(times),
        "Coverage": blank(times),
        "EV coverage": blank(times),
        "Margin": blank(bp),
        "Price": lambda v: num(v, 1),
        "Valued to": lambda v: v or "",
        "Value": lambda v: money(v),
        "IRR": lambda v: pct(v),
        "Status": str,
    }, "Borrower")


def _level3_table(level3: pd.DataFrame) -> str:
    rows = []
    for _, row in level3.iterrows():
        fmt = pct if row["input"] == "Discount rate" else times
        rng = fmt(row["low"]) if fmt(row["low"]) == fmt(row["high"]) else f"{fmt(row['low'])} to {fmt(row['high'])}"
        avg = fmt(row["average"])
        rows.append({"Technique": row["technique"], "Loans": row["loans"], "Fair value": row["value"], "Input": row["input"], "Range": rng, "Weighted average": avg})
    frame = pd.DataFrame(rows).set_index("Technique")
    return table_html(frame, {"Loans": lambda v: f"{int(v)}", "Fair value": lambda v: money(v), "Input": str, "Range": str, "Weighted average": str}, "Technique")


def _smooth_table(view: pd.DataFrame) -> str:
    frame = pd.DataFrame({
        "Volatility a year": view["volatility"],
        "Worst quarter": view["worst_quarter"],
        "When": view["worst_quarter_label"],
        "Return, whole period": view["total_return"],
        "IRR": view["irr"],
        "Largest fall on a widest-spread day": view["worst_day_change"],
    })
    return table_html(frame, {
        "Volatility a year": lambda v: pct(v, 2),
        "Worst quarter": lambda v: pct(v, 2),
        "When": str,
        "Return, whole period": lambda v: pct(v, 1),
        "IRR": lambda v: pct(v, 2),
        "Largest fall on a widest-spread day": lambda v: pct(v, 1),
    }, "Beta")


def write_outputs(r: Results, smooth: pd.DataFrame, out: pathlib.Path) -> pathlib.Path:
    """Writes report.html and the CSV files to out, and returns the report's path."""
    out.mkdir(parents=True, exist_ok=True)
    marks = r.marks.copy()
    marks["rating"] = marks["score"].map(val.notch)
    marks.to_csv(out / "marks.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d")
    r.bridge.to_csv(out / "bridge.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d")
    r.fund.to_csv(out / "fund_quarters.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d")
    r.cash.to_csv(out / "payments.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d")
    r.loans.to_csv(out / "loans.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d")
    r.stress.to_csv(out / "widest_spread_days.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d")
    r.level3.to_csv(out / "level3.csv", index=False, float_format="%.6f")
    r.sensitivity.to_csv(out / "sensitivity.csv", index=False, float_format="%.6f")
    smooth.drop(columns=["returns"]).to_csv(out / "beta.csv", index=False, float_format="%.6f")
    path = out / "report.html"
    path.write_text(render(r, smooth), encoding="utf-8")
    return path
