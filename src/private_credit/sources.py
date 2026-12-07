"""Downloads from FRED and SEC EDGAR, cached as raw files in data/cache/.

This is the only module that touches the network. Every file is saved
exactly as it was sent and read from the cache on later runs, so a second
run gives the same numbers as the first.

FRED series (all daily, in percent)
    BAMLH0A1HYBB   ICE BofA BB US High Yield Index option-adjusted spread
    BAMLH0A2HYB    ICE BofA Single-B US High Yield Index option-adjusted spread
    BAMLH0A3HYC    ICE BofA CCC & Lower US High Yield Index option-adjusted spread
    BAMLH0A0HYM2   ICE BofA US High Yield Index option-adjusted spread
    SOFR           Secured Overnight Financing Rate
    SOFR90DAYAVG   90-day average SOFR
    DGS1MO ... DGS7  US Treasury constant maturity yields, 1 month to 7 years

SEC EDGAR
    BXSL's filing list comes from data.sec.gov/submissions, and each 10-Q
    and 10-K from the EDGAR archive. The SEC asks every program to say who
    runs it, with a name and an email address, in its User-Agent header
    (SEC, Accessing EDGAR Data), and to keep to ten requests a second.
    Set SEC_USER_AGENT, for example "Jane Doe jane@example.com".
"""

from __future__ import annotations

import json
import os
import pathlib
import ssl
import time
import urllib.request

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
SPREAD_SERIES = ("BAMLH0A1HYBB", "BAMLH0A2HYB", "BAMLH0A3HYC", "BAMLH0A0HYM2")
RATE_SERIES = ("SOFR", "SOFR90DAYAVG")
TREASURY_SERIES = ("DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7")
SERIES = SPREAD_SERIES + RATE_SERIES + TREASURY_SERIES

SEC_SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SEC_ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
BXSL_CIK = 1736035
SEC_FORMS = ("10-Q", "10-K")
SEC_PAUSE = 0.2

USER_AGENT = "private-credit-valuation/0.2"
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


def fetch(url: str, path: pathlib.Path, refresh: bool = False, user_agent: str = USER_AGENT) -> bytes:
    """The bytes at url, saved to path the first time and read from there after."""
    if path.exists() and not refresh:
        return path.read_bytes()
    request = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(request, timeout=120, context=_ssl_context()) as response:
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


def sec_user_agent(given: str | None = None) -> str:
    agent = (given or os.environ.get("SEC_USER_AGENT", "")).strip()
    if "@" not in agent:
        raise RuntimeError(
            "SEC EDGAR asks every program for a name and an email address. Set SEC_USER_AGENT, "
            'for example SEC_USER_AGENT="Jane Doe jane@example.com", or pass --user-agent.'
        )
    return agent


def latest_filings(agent: str, cik: int = BXSL_CIK, count: int = 8, cache: pathlib.Path = DEFAULT_CACHE) -> list[dict]:
    """The company's latest `count` 10-Q and 10-K filings, oldest first. The
    filing list is downloaded again every time, since it grows."""
    body = fetch(SEC_SUBMISSIONS.format(cik=cik), cache / "sec" / f"CIK{cik:010d}.json", refresh=True, user_agent=agent)
    recent = json.loads(body)["filings"]["recent"]
    keys = ("form", "accessionNumber", "primaryDocument", "reportDate", "filingDate")
    rows = [dict(zip(keys, values)) for values in zip(*(recent[k] for k in keys))]
    chosen = [row for row in rows if row["form"] in SEC_FORMS][:count]
    return sorted(chosen, key=lambda row: row["reportDate"])


def filing_document(filing: dict, agent: str, cik: int = BXSL_CIK, cache: pathlib.Path = DEFAULT_CACHE,
                    refresh: bool = False) -> pathlib.Path:
    """One filing's main document, cached as data/cache/sec/<document>. A
    filing never changes, so a cached copy is kept unless refresh is set."""
    path = cache / "sec" / filing["primaryDocument"]
    if path.exists() and not refresh:
        return path
    accession = filing["accessionNumber"].replace("-", "")
    fetch(SEC_ARCHIVE.format(cik=cik, accession=accession, document=filing["primaryDocument"]), path, True, agent)
    time.sleep(SEC_PAUSE)
    return path
