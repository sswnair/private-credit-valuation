"""Command line interface.

    private-credit download     fetch the FRED series into data/cache
    private-credit run          value the loan book and write output/report.html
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


def cmd_run(args) -> int:
    from . import pipeline
    from .data import build_dataset
    from .report import money, pct, write_outputs

    dataset = build_dataset(args.cache, args.book, refresh=args.refresh)
    results = pipeline.run(dataset, beta=args.beta)
    betas = sorted({args.beta, 1.0, 0.5, 0.0}, reverse=True)
    smooth = pipeline.smoothing(dataset, betas, base=results)
    path = write_outputs(results, smooth, args.out)
    end = results.fund.iloc[-1]
    last = results.quarters[-1]
    print(f"Valued {len(results.loans)} loans at {len(results.fund)} quarter ends, the last on {last:%Y-%m-%d}.")
    print(f"Fair value {money(end['value'])}, {end['price']:.1f}% of par, {int(end['non_accrual'])} on non-accrual.")
    print(f"IRR since the first loan: {pct(results.fund_irr)}.")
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

    rn = sub.add_parser("run", help="value the loan book and write the report")
    rn.add_argument("--cache", type=pathlib.Path, default=pathlib.Path("data/cache"), help=cache_help)
    rn.add_argument("--book", type=pathlib.Path, default=None, help="folder with loans.csv and borrowers.csv (default data/loan-book)")
    rn.add_argument("--beta", type=float, default=1.0, help="share of index spread moves passed into discount margins (default 1)")
    rn.add_argument("--out", type=pathlib.Path, default=pathlib.Path("output"), help="where the report and CSV files go (default output)")
    rn.add_argument("--refresh", action="store_true", help="download the FRED series again first")
    rn.set_defaults(func=cmd_run)

    args = parser.parse_args(argv)
    if getattr(args, "book", "unset") is None:
        from .data import BOOK_DIR

        args.book = BOOK_DIR
    if getattr(args, "beta", 0.0) < 0:
        parser.error("--beta cannot be negative")
    try:
        return args.func(args)
    except (ValueError, RuntimeError, OSError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
