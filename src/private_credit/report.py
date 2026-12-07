"""The HTML report, summary.json and the CSV files behind them.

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

from .pipeline import Results, weighted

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


def billions(x, digits: int = 1) -> str:
    return f"${x / 1e9:,.{digits}f}bn"


# ---------------------------------------------------------------------------
# Charts

W, PAD_L, PAD_R, PAD_T, PAD_B = 760, 56, 120, 16, 32


def line_chart(series: dict[str, tuple[pd.Series, str]], chart_id: str, fmt, height: int = 280, baseline=None) -> str:
    """Daily lines with a hover crosshair. series maps a label to (values
    indexed by date, color variable); all share one index. The x axis marks
    the first day and the first day of each month."""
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
    last_label = -1e9
    for i, d in enumerate(index):
        if (i == 0 or d.month != index[i - 1].month) and x(i) - last_label > 60:
            label = f"{d:%b} {d.day}" if i == 0 else f"{d:%b}"
            parts.append(f'<text x="{x(i):.1f}" y="{height - 10}" class="axis" text-anchor="middle">{esc(label)}</text>')
            last_label = x(i)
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
    nudged = any(abs(yy - y(last)) > 0.5 for yy, _, last in ends)
    end_x = x(n - 1)
    for yy, name, last in ends:
        parts.append(f'<circle cx="{end_x:.1f}" cy="{y(last):.1f}" r="4" class="dot" style="fill:var({colors[name]})"/>')
        if nudged:
            parts.append(f'<polyline points="{end_x + 6:.1f},{y(last):.1f} {end_x + 10:.1f},{yy:.1f} {end_x + 13:.1f},{yy:.1f}" class="leader" style="stroke:var({colors[name]})"/>')
        parts.append(f'<text x="{end_x + (16 if nudged else 8):.1f}" y="{yy + 4:.1f}" class="direct">{esc(fmt(last))}</text>')
    payload = {
        "x0": PAD_L, "w": plot_w,
        "dates": [day(d) for d in index],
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
    lo, hi = lo - (pad if lo < 0 else 0), hi + (pad if hi > 0 else 0)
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
        parts.append(f'<rect x="{x0:.1f}" y="{top}" width="{max(x1 - x0, 1.5):.1f}" height="{bar_h}" rx="3" style="fill:var({color})" data-tip="{esc(name)}: {esc(fmt(value, 1, True))}"/>')
        parts.append(f'<text x="{x1 + 6:.1f}" y="{top + bar_h / 2 + 4:.1f}" class="value">{esc(fmt(value, 1, not is_total))}</text>')
        if not is_total:
            parts.append(f'<line x1="{x(b):.1f}" x2="{x(b):.1f}" y1="{top + bar_h}" y2="{top + row_h + 6}" class="step"/>')
    parts.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{PAD_T}" y2="{height - 24}" class="baseline"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def paired_bars(groups: list[str], first: list[float], second: list[float], names: tuple[str, str], chart_id: str, fmt) -> str:
    """Two horizontal bars per group: first in --s1, second in --s2."""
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
        for k, (value, color, what) in enumerate(((a, "--s1", names[0]), (b, "--s2", names[1]))):
            y0 = top + k * row_h + 3
            x0, x1 = sorted((x(0), x(value)))
            parts.append(f'<rect x="{x0:.1f}" y="{y0}" width="{max(x1 - x0, 1):.1f}" height="{row_h - 6}" rx="3" style="fill:var({color})" data-tip="{esc(name)}, {esc(what)}: {esc(fmt(value))}"/>')
            tx = x1 + 5 if value >= 0 else x0 - 5
            anchor = "start" if value >= 0 else "end"
            parts.append(f'<text x="{tx:.1f}" y="{y0 + row_h / 2 + 1:.1f}" class="value" text-anchor="{anchor}">{esc(fmt(value))}</text>')
    parts.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{PAD_T}" y2="{height - 24}" class="baseline"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def whole(x) -> str:
    return f"{int(round(float(x))):,}"


def points(x, digits: int = 2, sign: bool = True) -> str:
    """A price change in points of par."""
    return num(x, digits, sign)


def quarter_name(date) -> str:
    """The quarter that ends on or after a date, for example "Q1 2025"."""
    date = pd.Timestamp(date)
    return f"Q{date.quarter} {date.year}"


# ---------------------------------------------------------------------------
# Numbers the report and the website use

def headline(r: Results) -> dict:
    lv, bt = r.live, r.backtest
    loans = lv.loans
    par = loans["par"]
    usd = lambda col: float((par * loans[col]).sum() / 100)
    change = usd("price_market") - usd("price")
    q = bt.quarters
    l3 = r.level3.iloc[-1] if len(r.level3) else None
    return {
        "fund": "Blackstone Secured Lending Fund (BXSL)",
        "schedule_date": f"{lv.start:%Y-%m-%d}",
        "market_date": f"{lv.end:%Y-%m-%d}",
        "loans": int(len(loans)),
        "par_usd": float(par.sum()),
        "fair_value_usd": float(loans["fair_value"].sum()),
        "reported_price": weighted(loans["price"], par),
        "market_price": weighted(loans["price_market"], par),
        "fit_price": weighted(loans["price_fit"], par),
        "change_points": weighted(loans["price_market"] - loans["price"], par),
        "carry_points": weighted(loans["carry"], par),
        "rates_points": weighted(loans["rates"], par),
        "spread_points": weighted(loans["spread_effect"], par),
        "change_usd": change,
        "carry_usd": usd("carry"),
        "rates_usd": usd("rates"),
        "spread_usd": usd("spread_effect"),
        "change_per_share": change / lv.shares if lv.shares else float("nan"),
        "nav_per_share": float(r.fund.set_index("date")["nav_per_share"].get(lv.start, np.nan)),
        "beta": float(bt.beta),
        "quarters": int(len(q)),
        "first_quarter": f"{q['quarter'].iloc[0]}" if len(q) else None,
        "error_flat": float(q["error_flat"].mean()) if len(q) else float("nan"),
        "error_fit": float(q["error_loo"].mean()) if len(q) else float("nan"),
        "error_full": float(q["error_full"].mean()) if len(q) else float("nan"),
        "median_unchanged": int((q["median_change"].abs() < 0.005).sum()) if len(q) else 0,
        "loan_specific_usd": float(q["loan_specific_usd"].sum()) if len(q) else float("nan"),
        "yield_average": float(l3["yield_average"]) if l3 is not None else float("nan"),
        "bxsl_yield_average": float(l3["bxsl_average"]) if l3 is not None else float("nan"),
        "held_loans": int(len(lv.held)),
        "held_fair_value_usd": float(lv.held["fair_value"].sum()) if len(lv.held) else 0.0,
        "index": r.index,
    }


def findings(r: Results, h: dict) -> list[str]:
    q = r.backtest.quarters
    out = []
    if len(q):
        out.append(
            f"BXSL's marks did not follow public spreads. Fitted over {count(len(q))} quarters, its marks passed on "
            f"{pct(h['beta'], 0)} of the moves in the ICE BofA {INDEX_NAMES[r.index]} spread. Re-marking every loan with "
            f"the full move missed BXSL's next marks by {num(h['error_full'], 2)} points a loan on average. Assuming no "
            f"change at all missed by {num(h['error_flat'], 2)}."
        )
        worst = q.loc[q["loan_specific_usd"].idxmin()]
        out.append(
            f"Most marks stay put. The median loan's mark did not change in {count(h['median_unchanged'])} of "
            f"{count(len(q))} quarters. Losses came loan by loan: {int(q['down_5'].sum())} times a loan BXSL kept "
            f"lost more than 5 points in a quarter, and loan-specific markdowns came to "
            f"{money(abs(h['loan_specific_usd']) / 1e6, 0)} in all. The worst quarter was "
            f"{quarter_name(worst['date1'])}, at {money(abs(worst['loan_specific_usd']) / 1e6, 0)}."
        )
    if np.isfinite(h["yield_average"]) and np.isfinite(h["bxsl_yield_average"]):
        out.append(
            f"The calibration agrees with BXSL's own inputs. On {day(h['schedule_date'])} the calibrated yields "
            f"average {pct(h['yield_average'], 2)}, weighted by fair value. BXSL reported a weighted average "
            f"discount rate of {pct(h['bxsl_yield_average'], 2)} for first lien loans valued by yield analysis."
        )
    moved = "takes" if h["spread_points"] < 0 else "adds"
    where = "off" if h["spread_points"] < 0 else "to"
    rates = "add" if h["rates_points"] >= 0 else "take off"
    worth = "less" if h["change_usd"] < 0 else "more"
    out.append(
        f"Since {day(h['schedule_date'])}, the move in public spreads {moved} {num(abs(h['spread_points']), 2)} points "
        f"{where} the book. Pull to par adds {num(h['carry_points'], 2)} and base rates {rates} "
        f"{num(abs(h['rates_points']), 2)}. At public spreads the loans are worth {money(abs(h['change_usd']) / 1e6, 1)} "
        f"{worth} than their reported marks, ${abs(h['change_per_share']):.2f} for each BXSL share."
    )
    return out


# ---------------------------------------------------------------------------
# Tables and wording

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


INDEX_NAMES = {"BB": "BB", "B": "single-B", "CCC": "CCC and lower", "HY": "US high yield"}


def tiles_html(items: list[tuple[str, str, str]]) -> str:
    return "".join(
        f'<div class="tile"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div><div class="k">{esc(note)}</div></div>'
        for k, v, note in items
    )


def render(r: Results) -> str:
    h = headline(r)
    lv, bt = r.live, r.backtest
    q = bt.quarters
    start, end = lv.start, lv.end
    index_name = INDEX_NAMES[r.index]

    tiles = tiles_html([
        (f"Reported, {day(start)}", f"{num(h['reported_price'], 2)}", "percent of par"),
        (f"At public spreads, {day(end)}", f"{num(h['market_price'], 2)}", f"{points(h['change_points'])} points"),
        ("Difference in value", money(h["change_usd"] / 1e6, 1, True), f"{'-' if h['change_per_share'] < 0 else '+'}${abs(h['change_per_share']):.2f} a share"),
        ("Spread moves passed into past marks", pct(h["beta"], 0), f"fitted over {count(len(q))} quarters"),
    ])
    finding_html = "".join(f"<li>{esc(t)}</li>" for t in findings(r, h))

    path = lv.path
    live_chart = line_chart(
        {"At public spreads": (path["full"], "--s2"), "As BXSL has marked": (path["fit"], "--s1")},
        "live", lambda v: num(v, 2), height=260, baseline=h["reported_price"],
    )
    bridge = waterfall(
        [("Pull to par", h["carry_usd"] / 1e6), ("Base rates", h["rates_usd"] / 1e6), ("Public spreads", h["spread_usd"] / 1e6)],
        "Change in value", "bridge",
    )

    movers = lv.loans.assign(usd=lv.loans["par"] * (lv.loans["price_market"] - lv.loans["price"]) / 100)
    movers = movers.nsmallest(10, "usd").set_index("issuer")
    quarter_table = _quarter_table(q)
    quarter_chart = paired_bars(
        [quarter_name(d) for d in q["date1"]], list(q["actual"]), list(q["spread_effect"] + q["carry"] + q["rates"]),
        ("BXSL's marks", "at public spreads"), "quarters", lambda v: num(v, 2, True),
    )
    concentration = _concentration_table(q)
    last_q = bt.loans[bt.loans["quarter"] == q["quarter"].iloc[-1]] if len(q) else bt.loans
    worst_table = _worst_table(last_q)
    level3_table = _level3_table(r.level3)
    beta_table = _beta_table(bt.betas)
    held = lv.held

    filings = sorted({f"{d:%B} {d.day}, {d.year}" for d in r.fund["date"]}, key=lambda s: pd.Timestamp(s))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BXSL first lien marks</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>BXSL's first lien loans at public market spreads</h1>
<p class="sub">Blackstone Secured Lending Fund's first lien SOFR loans as reported on {day(start)}, re-marked to {day(end)} with the
Treasury curve, SOFR and the ICE BofA {esc(index_name)} high yield spread.</p>
<div class="tiles">{tiles}</div>
<ol class="findings">{finding_html}</ol>

<h2>Since the last report</h2>
<p>{count(h['loans'], True)} performing loans, {billions(h['par_usd'])} of par, re-marked every business day from {day(start)}.
The orange line moves each discount margin one for one with the {esc(index_name)} spread. The blue line passes on the share BXSL's
marks have passed on in the past, {pct(h['beta'], 0)}, so it moves with base rates and pull to par only. The gray line is the reported mark.</p>
{live_chart}
{legend([("At public spreads", "--s2"), ("As BXSL has marked", "--s1")])}
<h3>What moved the value</h3>
{bridge}
<h3>Largest changes at public spreads</h3>
<p>The loans with the most value at stake: large, long to maturity, or both.</p>
{_movers_table(movers)}
<p class="note">{count(len(held), True)} loans on non-accrual or due within three months ({money(h['held_fair_value_usd'] / 1e6, 1)}) are held at their reported marks.</p>

<h2>Quarter by quarter</h2>
<p>Each quarter starts from BXSL's marks, re-marks the loans to the next quarter end, and compares the result with BXSL's next marks.
Only loans in both reports count; loans repaid or amended in between drop out. Changes are in points of par, weighted by par.</p>
{quarter_chart}
{legend([("BXSL's marks", "--s1"), ("At public spreads", "--s2")])}
{quarter_table}
<p class="note">Loan-specific is what is left of BXSL's change after pull to par, base rates and the share of the spread move it passes on.
Errors are mean absolute differences from BXSL's next marks, in points a loan. The beta for each quarter's error is fitted on the other quarters only.</p>

<h3>Where the changes came from</h3>
{concentration}
<h3>Largest loan-specific markdowns, {quarter_name(q['date1'].iloc[-1]) if len(q) else ''}</h3>
{worst_table}

<h2>Checking the calibration</h2>
<p>BXSL reports the range and weighted average of the discount rates it uses for first lien loans valued by yield analysis.
The calibrated yield of each loan here is the single rate that discounts its projected cash flows to its mark.</p>
{level3_table}
<p class="note">BXSL's figures cover all its first lien loans valued by yield analysis, in every currency. The calibrated yields cover its
performing first lien loans on SOFR in US dollars. The calibrated range shown is the 5th to the 95th percentile.</p>

<h2>How much of the market to pass on</h2>
<p>Mean absolute error against BXSL's next marks, in points a loan, averaged over the quarters, for a range of pass-through shares.</p>
{beta_table}

<h2>Method and limits</h2>
<ul>
<li>Loans: BXSL's first lien debt on SOFR in US dollars. Positions with the same issuer, maturity, spread and floor are one loan, and
the price is fair value over par. The schedule does not give payment dates, amortization or call protection, so every loan pays quarterly
on calendar quarter ends and repays at maturity.</li>
<li>Calibration: the discount margin that prices each loan at its mark, with SOFR projected from the Treasury curve plus the gap
between SOFR and one-month bills.</li>
<li>Pricing to the stated maturity makes the loans more sensitive to spreads than they would be if repaid early, as most are.</li>
<li>Public spreads are high yield bond spreads, not loan spreads. They stand in for the market for comparable credit.</li>
<li>The value at public spreads covers the performing first lien loans only. It is not a forecast of BXSL's net asset value, which also
moves with income, other investments, debt and distributions.</li>
</ul>

<h2>Sources</h2>
<ul>
<li>Blackstone Secured Lending Fund, Forms 10-Q and 10-K, consolidated schedules of investments and fair value notes for {esc(joined(filings))},
inline XBRL from SEC EDGAR.</li>
<li>ICE BofA {esc(index_name)} US High Yield Index option-adjusted spread, retrieved from FRED, Federal Reserve Bank of St. Louis. ICE does not
allow the series to be republished, so this report shows only values worked out from it.</li>
<li>Secured Overnight Financing Rate and 90-day average SOFR, Federal Reserve Bank of New York, retrieved from FRED.</li>
<li>Market yield on US Treasury securities at constant maturity, 1 month to 7 years, Board of Governors of the Federal Reserve System, retrieved from FRED.</li>
</ul>
<p class="note">Generated by private-credit-valuation. CSV files of every table sit next to this report.</p>
</main>
<div id="tip"></div>
<script>{SCRIPT}</script>
</body>
</html>
"""


def _movers_table(movers: pd.DataFrame) -> str:
    view = pd.DataFrame({
        "Industry": movers["industry"],
        "Par": movers["par"],
        "Reported": movers["price"],
        "At public spreads": movers["price_market"],
        "Change": movers["usd"],
    }, index=movers.index)
    return table_html(view, {
        "Industry": str,
        "Par": lambda v: money(v / 1e6, 1),
        "Reported": lambda v: num(v, 2),
        "At public spreads": lambda v: num(v, 2),
        "Change": lambda v: money(v / 1e6, 1, True),
    }, "Borrower")


def _quarter_table(q: pd.DataFrame) -> str:
    view = pd.DataFrame({
        "Loans": q["loans"].astype(int),
        "BXSL change": q["actual"],
        "Pull to par": q["carry"],
        "Base rates": q["rates"],
        "Public spreads": q["spread_effect"],
        "Loan-specific": q["loan_specific"],
        "Error, no change": q["error_flat"],
        "Error, fitted": q["error_loo"],
        "Error, public spreads": q["error_full"],
    })
    view.index = [quarter_name(d) for d in q["date1"]]
    two = lambda v: num(v, 2, True)
    plain = lambda v: num(v, 2)
    return table_html(view, {
        "Loans": whole, "BXSL change": two, "Pull to par": two, "Base rates": two, "Public spreads": two,
        "Loan-specific": two, "Error, no change": plain, "Error, fitted": plain, "Error, public spreads": plain,
    }, "Quarter")


def _concentration_table(q: pd.DataFrame) -> str:
    view = pd.DataFrame({
        "Median loan": q["median_change"],
        "Loans down over 5 points": q["down_5"].astype(int),
        "Loan-specific, all loans": q["loan_specific_usd"],
        "Ten largest markdowns": q["worst10_usd"],
        "New non-accruals": q["new_non_accrual"].astype(int),
    })
    view.index = [quarter_name(d) for d in q["date1"]]
    return table_html(view, {
        "Median loan": lambda v: num(v, 2, True),
        "Loans down over 5 points": whole,
        "Loan-specific, all loans": lambda v: money(v / 1e6, 1, True),
        "Ten largest markdowns": lambda v: money(v / 1e6, 1, True),
        "New non-accruals": whole,
    }, "Quarter")


def _worst_table(loans: pd.DataFrame) -> str:
    if loans.empty:
        return ""
    w = loans.assign(usd=loans["par"] * loans["loan_specific"] / 100).nsmallest(10, "usd").set_index("issuer")
    view = pd.DataFrame({
        "Industry": w["industry"], "Mark before": w["price"], "Mark after": w["price1"],
        "Non-accrual after": w["non_accrual1"].map({True: "yes", False: ""}), "Loan-specific": w["usd"],
    }, index=w.index)
    return table_html(view, {
        "Industry": str, "Mark before": lambda v: num(v, 2), "Mark after": lambda v: num(v, 2),
        "Non-accrual after": str, "Loan-specific": lambda v: money(v / 1e6, 1, True),
    }, "Borrower")


def _level3_table(level3: pd.DataFrame) -> str:
    view = pd.DataFrame({
        "Loans": level3["loans"].astype(int),
        "Calibrated, average": level3["yield_average"],
        "BXSL, weighted average": level3["bxsl_average"],
        "Calibrated range": [f"{pct(a, 1)} to {pct(b, 1)}" for a, b in zip(level3["yield_low"], level3["yield_high"])],
        "BXSL range": [f"{pct(a, 1)} to {pct(b, 1)}" for a, b in zip(level3["bxsl_low"], level3["bxsl_high"])],
    })
    view.index = [day(d) for d in level3["date"]]
    return table_html(view, {
        "Loans": whole, "Calibrated, average": lambda v: pct(v, 2), "BXSL, weighted average": lambda v: pct(v, 2),
        "Calibrated range": str, "BXSL range": str,
    }, "Quarter end")


def _beta_table(betas: pd.DataFrame) -> str:
    view = betas.copy()
    view.index = ["No change" if np.isnan(b) else f"{b:.0%} of the spread move" for b in view["beta"]]
    return table_html(view[["error"]].rename(columns={"error": "Mean absolute error"}), {"Mean absolute error": lambda v: num(v, 3)}, "Re-mark")


def write_outputs(r: Results, out: pathlib.Path) -> pathlib.Path:
    """Writes report.html, summary.json and the CSV files to out, and
    returns the report's path. No column holds an ICE series."""
    out.mkdir(parents=True, exist_ok=True)
    keep = ["loan_id", "issuer", "industry", "par", "fair_value", "price", "dm0", "yield0", "duration0",
            "price_carry", "price_rates", "price_market", "price_fit", "carry", "rates", "spread_effect"]
    r.live.loans[keep].to_csv(out / "live_loans.csv", index=False, float_format="%.6f")
    r.live.path.to_csv(out / "live_path.csv", float_format="%.6f", date_format="%Y-%m-%d")
    r.backtest.loans.drop(columns=["book_fair_value"], errors="ignore").to_csv(out / "backtest_loans.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d")
    r.backtest.quarters.to_csv(out / "backtest_quarters.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d")
    r.backtest.betas.to_csv(out / "beta.csv", index=False, float_format="%.6f")
    r.level3.to_csv(out / "level3.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d")
    h = headline(r)
    (out / "summary.json").write_text(json.dumps(h, indent=2, default=float) + "\n", encoding="utf-8")
    path = out / "report.html"
    path.write_text(render(r), encoding="utf-8")
    return path
