"""Command line interface.

    private-credit download     fetch the FRED series into data/cache
    private-credit schedules    read BXSL's latest 10-Q and 10-K filings into data/bxsl
    private-credit run          re-mark BXSL's first lien loans and write output/report.html
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from . import __version__

EXIT_OK, EXIT_ERROR = 0, 1


def cmd_download(args) -> int:
    from .sources import download_all

    download_all(args.cache, refresh=args.refresh)
    return EXIT_OK


def cmd_schedules(args) -> int:
    from . import sec, sources

    if args.files:
        paths = args.files
    else:
        agent = sources.sec_user_agent(args.user_agent)
        filings = sources.latest_filings(agent, count=args.count, cache=args.cache)
        paths = []
        for filing in filings:
            paths.append(sources.filing_document(filing, agent, cache=args.cache, refresh=args.refresh))
            print(f"{filing['form']:<5} for {filing['reportDate']}, filed {filing['filingDate']}: {filing['primaryDocument']}")
    parsed = [sec.parse_filing(path) for path in paths]
    written = sec.write_schedules(parsed, args.out)
    for path in written:
        if path.name != "fund.csv":
            frame = sec.read_schedule_csv(path)
            invested = frame.loc[frame["section"] != "Cash and Cash Equivalents", "fair_value"].sum()
            print(f"{path.name}: {len(frame)} positions, investments at fair value ${invested / 1e9:,.2f}bn")
    print(f"Schedules: {args.out}")
    return EXIT_OK


def cmd_run(args) -> int:
    from . import pipeline
    from .data import build_dataset
    from .report import headline, write_outputs

    dataset = build_dataset(args.cache, args.schedules, refresh=args.refresh)
    results = pipeline.run(dataset, index=args.index)
    path = write_outputs(results, args.out)
    h = headline(results)
    print(f"Re-marked {h['loans']} BXSL first lien loans from {h['schedule_date']} to {h['market_date']}.")
    sign = "-" if h["change_usd"] < 0 else "+"
    print(f"Reported {h['reported_price']:.2f}, at public spreads {h['market_price']:.2f}: "
          f"{sign}${abs(h['change_usd']) / 1e6:,.1f}m, {sign}${abs(h['change_per_share']):.2f} a share.")
    if h["quarters"]:
        print(f"Over {h['quarters']} quarters BXSL's marks passed on {h['beta']:.0%} of spread moves. Mean error against "
              f"its next marks: {h['error_flat']:.2f} points with no change, {h['error_full']:.2f} at public spreads.")
    print(f"Report: {path}")
    return EXIT_OK


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="private-credit", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    cache_help = "where raw downloads are kept (default data/cache)"
    dl = sub.add_parser("download", help="download the FRED series into the cache")
    dl.add_argument("--cache", type=pathlib.Path, default=pathlib.Path("data/cache"), help=cache_help)
    dl.add_argument("--refresh", action="store_true", help="download again even if the files are cached")
    dl.set_defaults(func=cmd_download)

    sc = sub.add_parser("schedules", help="read BXSL's schedules of investments from its 10-Q and 10-K filings")
    sc.add_argument("files", nargs="*", type=pathlib.Path, help="filings already downloaded (inline XBRL .htm); without them, the latest come from SEC EDGAR")
    sc.add_argument("--count", type=int, default=8, help="how many of the latest 10-Q and 10-K filings to read (default 8)")
    sc.add_argument("--user-agent", default=None, help="name and email for SEC EDGAR (default: the SEC_USER_AGENT variable)")
    sc.add_argument("--cache", type=pathlib.Path, default=pathlib.Path("data/cache"), help=cache_help)
    sc.add_argument("--out", type=pathlib.Path, default=None, help="where the schedule CSV files go (default data/bxsl)")
    sc.add_argument("--refresh", action="store_true", help="download the filings again even if they are cached")
    sc.set_defaults(func=cmd_schedules)

    rn = sub.add_parser("run", help="re-mark the loans and write the report")
    rn.add_argument("--cache", type=pathlib.Path, default=pathlib.Path("data/cache"), help=cache_help)
    rn.add_argument("--schedules", type=pathlib.Path, default=None, help="folder with the schedule CSV files (default data/bxsl)")
    rn.add_argument("--index", choices=["BB", "B", "CCC", "HY"], default="B", help="ICE BofA high yield index whose spread moves the loans (default B)")
    rn.add_argument("--out", type=pathlib.Path, default=pathlib.Path("output"), help="where the report and CSV files go (default output)")
    rn.add_argument("--refresh", action="store_true", help="download the FRED series again first")
    rn.set_defaults(func=cmd_run)

    args = parser.parse_args(argv)
    from .data import SCHEDULE_DIR

    if getattr(args, "schedules", "unset") is None:
        args.schedules = SCHEDULE_DIR
    if getattr(args, "out", "unset") is None:
        args.out = SCHEDULE_DIR
    try:
        return args.func(args)
    except (ValueError, RuntimeError, OSError, KeyError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
