"""Write the figures in docs/ as standalone SVG files, from a run's output.

    private-credit run                                 writes output/
    python scripts/make_figures.py                     reads output/, writes docs/live.svg and docs/quarters.svg
    python scripts/make_figures.py --run X --out Y     reads X, writes to Y

The figures use plain colors and no scripts, so they show the same anywhere
an image does, the README on GitHub included. Like the report, they show
only values worked out from the ICE spreads, never the spreads.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from private_credit.report import _ticks, day, quarter_name  # noqa: E402

WIDTH = 808
BLUE, ORANGE, GRAY, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#9a998f", "#0b0b0b", "#52514e", "#ecebe7"
STYLE = f"""<style>
text {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; }}
.title {{ font-size: 15px; font-weight: 600; fill: {INK}; }}
.legend-text {{ font-size: 13px; fill: {MUTED}; }}
.chart text {{ font-size: 12px; }}
.chart .axis {{ fill: {MUTED}; }}
.chart .value {{ fill: {INK}; }}
.chart .grid {{ stroke: {GRID}; stroke-width: 1; }}
.chart .base {{ stroke: #c9c5b9; stroke-width: 1; }}
</style>"""


def minus(text: str) -> str:
    return text.replace("-", "−")


def page(title: str, legend: list[tuple[str, str, str]], chart: str, chart_height: int) -> str:
    """The frame both figures share: a title, a legend row and the chart below them."""
    height = 76 + chart_height + 20
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{title}">',
        STYLE,
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="38" class="title">{title}</text>',
    ]
    x = 24.0
    for kind, color, label in legend:
        if kind == "box":
            parts.append(f'<rect x="{x:.1f}" y="57" width="12" height="12" rx="3" fill="{color}"/>')
            x += 18
        else:
            dash = ' stroke-dasharray="4 3"' if kind == "dash" else ""
            parts.append(f'<line x1="{x:.1f}" x2="{x + 18:.1f}" y1="63" y2="63" stroke="{color}" stroke-width="2.5"{dash}/>')
            x += 24
        parts.append(f'<text x="{x:.1f}" y="67" class="legend-text">{label}</text>')
        x += 7.4 * len(label) + 22
    parts.append(f'<svg x="24" y="76" width="760" height="{chart_height}" viewBox="0 0 760 {chart_height}" class="chart" overflow="visible">')
    parts.append(chart)
    parts.append("</svg></svg>")
    return "\n".join(parts) + "\n"


def live_figure(path: pd.DataFrame, summary: dict) -> str:
    height, left, right, top, bottom = 300, 56, 80, 10, 32
    reported = summary["reported_price"]
    lo = min(path["full"].min(), path["fit"].min(), reported)
    hi = max(path["full"].max(), path["fit"].max(), reported)
    pad = (hi - lo) * 0.08 or 0.5
    lo, hi = lo - pad, hi + pad
    plot_w, plot_h, n = 760 - left - right, height - top - bottom, len(path)

    def x(i):
        return left + plot_w * i / max(n - 1, 1)

    def y(v):
        return top + plot_h * (1 - (v - lo) / (hi - lo))

    parts = []
    for t in _ticks(lo, hi):
        parts.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 8}" y="{y(t) + 4:.1f}" class="axis" text-anchor="end">{t:.2f}</text>')
    last_label = -1e9
    for i, d in enumerate(path.index):
        if (i == 0 or d.month != path.index[i - 1].month) and x(i) - last_label > 60:
            label = f"{d:%b} {d.day}" if i == 0 else f"{d:%b}"
            parts.append(f'<text x="{x(i):.1f}" y="{height - 8}" class="axis" text-anchor="middle">{label}</text>')
            last_label = x(i)
    parts.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{y(reported):.1f}" y2="{y(reported):.1f}" stroke="{GRAY}" stroke-width="1.5" stroke-dasharray="4 3"/>')
    ends = []
    for column, color in (("fit", BLUE), ("full", ORANGE)):
        points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(path[column]) if not math.isnan(v))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        last = float(path[column].iloc[-1])
        parts.append(f'<circle cx="{x(n - 1):.1f}" cy="{y(last):.1f}" r="4" fill="{color}" stroke="#ffffff" stroke-width="2"/>')
        ends.append([y(last), f"{last:.2f}"])
    ends.sort()
    if len(ends) == 2 and ends[1][0] - ends[0][0] < 14:
        ends[1][0] = ends[0][0] + 14
    for yy, label in ends:
        parts.append(f'<text x="{x(n - 1) + 8:.1f}" y="{yy + 4:.1f}" class="value">{label}</text>')
    title = f"BXSL's performing first lien loans since {day(summary['schedule_date'])}, percent of par"
    legend = [("line", ORANGE, "At public spreads"), ("line", BLUE, "As BXSL has marked"), ("dash", GRAY, "Reported mark")]
    return page(title, legend, "\n".join(parts), height)


def quarters_figure(quarters: pd.DataFrame) -> str:
    left, right, row_h, top = 80, 60, 20, 6
    actual = quarters["actual"].tolist()
    public = (quarters["carry"] + quarters["rates"] + quarters["spread_effect"]).tolist()
    lo, hi = min(0.0, *actual, *public), max(0.0, *actual, *public)
    pad = (hi - lo) * 0.08 or 0.1
    lo, hi = lo - pad, hi + pad
    plot_w = 760 - left - right
    height = top + len(quarters) * (2 * row_h + 10) + 26

    def x(v):
        return left + plot_w * (v - lo) / (hi - lo)

    parts = []
    for t in _ticks(lo, hi, 6):
        parts.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{height - 22}" class="grid"/>')
        parts.append(f'<text x="{x(t):.1f}" y="{height - 6}" class="axis" text-anchor="middle">{minus(f"{t:+.1f}" if t else "0")}</text>')
    for g, (date, a, b) in enumerate(zip(quarters["date1"], actual, public)):
        y0 = top + g * (2 * row_h + 10)
        parts.append(f'<text x="{left - 10}" y="{y0 + row_h + 4:.1f}" class="axis" text-anchor="end">{quarter_name(date)}</text>')
        for k, (value, color) in enumerate(((a, BLUE), (b, ORANGE))):
            yy = y0 + k * row_h + 2
            x0, x1 = sorted((x(0), x(value)))
            parts.append(f'<rect x="{x0:.1f}" y="{yy}" width="{max(x1 - x0, 1):.1f}" height="{row_h - 5}" rx="3" fill="{color}"/>')
            tx, anchor = (x1 + 5, "start") if value >= 0 else (x0 - 5, "end")
            parts.append(f'<text x="{tx:.1f}" y="{yy + row_h / 2 + 2:.1f}" class="value" text-anchor="{anchor}">{minus(f"{value:+.2f}")}</text>')
    parts.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{top}" y2="{height - 22}" class="base"/>')
    title = "Change in BXSL's marks each quarter, and the change at public spreads, points of par"
    return page(title, [("box", BLUE, "BXSL's marks"), ("box", ORANGE, "At public spreads")], "\n".join(parts), height)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=pathlib.Path, default=ROOT / "output", help="the output folder of a run")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs")
    args = parser.parse_args(argv)
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    path = pd.read_csv(args.run / "live_path.csv", parse_dates=["date"]).set_index("date")
    quarters = pd.read_csv(args.run / "backtest_quarters.csv", parse_dates=["date1"])
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in (("live", live_figure(path, summary)), ("quarters", quarters_figure(quarters))):
        target = args.out / f"{name}.svg"
        target.write_text(text, encoding="utf-8")
        print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
