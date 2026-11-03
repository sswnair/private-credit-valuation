"""Downloads from FRED, cached as raw files in data/cache/.

This is the only module that touches the network. Every file is saved
exactly as FRED sends it and read from the cache on later runs, so a second
run gives the same numbers as the first.

Series (all daily, in percent)
    BAMLH0A1HYBB   ICE BofA BB US High Yield Index option-adjusted spread
    BAMLH0A2HYB    ICE BofA Single-B US High Yield Index option-adjusted spread
    BAMLH0A3HYC    ICE BofA CCC & Lower US High Yield Index option-adjusted spread
    BAMLH0A0HYM2   ICE BofA US High Yield Index option-adjusted spread
    SOFR           Secured Overnight Financing Rate
    SOFR90DAYAVG   90-day average SOFR
    DGS1MO ... DGS7  US Treasury constant maturity yields, 1 month to 7 years
"""

from __future__ import annotations

import pathlib
import ssl
import time
import urllib.request

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
SPREAD_SERIES = ("BAMLH0A1HYBB", "BAMLH0A2HYB", "BAMLH0A3HYC", "BAMLH0A0HYM2")
RATE_SERIES = ("SOFR", "SOFR90DAYAVG")
TREASURY_SERIES = ("DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7")
SERIES = SPREAD_SERIES + RATE_SERIES + TREASURY_SERIES

USER_AGENT = "private-credit-valuation/0.1"
DEFAULT_CACHE = pathlib.Path("data/cache")


def _ssl_context() -> ssl.SSLContext:
    """Python from python.org on macOS ships without root certificates until
    its Install Certificates script is run, so use certifi's bundle when it
    is installed."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def fetch(url: str, path: pathlib.Path, refresh: bool = False) -> bytes:
    """The bytes at url, saved to path the first time and read from there after."""
    if path.exists() and not refresh:
        return path.read_bytes()
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60, context=_ssl_context()) as response:
        body = response.read()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return body


def fred_series(series: str, cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False) -> str:
    """One FRED series as CSV text, cached as data/cache/fred/<series>.csv."""
    path = cache / "fred" / f"{series}.csv"
    cached = path.exists() and not refresh
    body = fetch(FRED_URL.format(series=series), path, refresh).decode("utf-8")
    if not cached:
        time.sleep(0.5)
    return body


def download_all(cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False, log=print) -> None:
    for series in SERIES:
        text = fred_series(series, cache, refresh)
        lines = [line for line in text.splitlines() if line.strip()]
        first, last = lines[1].split(",")[0], lines[-1].split(",")[0]
        log(f"{series:<14} {len(lines) - 1:>6} observations, {first} to {last}")
