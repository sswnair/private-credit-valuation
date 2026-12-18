"""FRED downloads: the API with a key, the graph download, the checks and the
tries. Nothing here goes online."""

import io
import json
import math
import urllib.error

import pytest

from private_credit import sources
from private_credit.data import parse_fred_csv

GRAPH = b"observation_date,SOFR\n2026-12-16,4.18\n2026-12-17,4.17\n"
API = {"observations": [
    {"realtime_start": "2026-12-18", "realtime_end": "2026-12-18", "date": "2026-12-16", "value": "4.18"},
    {"realtime_start": "2026-12-18", "realtime_end": "2026-12-18", "date": "2026-12-17", "value": "."},
]}
PAGE = b"<!DOCTYPE html><html><head><title>FRED</title>"


def serve(answers, asked=None):
    """A stand-in for _get: the answer for any URL starting with a key of
    answers, and an error for any other."""

    def get(url, user_agent, accept, attempts, pause, timeout):
        if asked is not None:
            asked.append(url)
        for start, answer in answers.items():
            if url.startswith(start):
                if isinstance(answer, Exception):
                    raise answer
                return answer
        raise urllib.error.URLError("no network")

    return get


def test_the_api_answer_reads_like_the_graph_download():
    series = parse_fred_csv(sources.fred_api_csv(API, "SOFR"), "SOFR")
    assert series.iloc[0] == 4.18 and math.isnan(series.iloc[1])
    with pytest.raises(ValueError):
        sources.fred_api_csv({"error_code": 400}, "SOFR")


def test_with_a_key_the_series_comes_from_the_api(tmp_path, monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "abc123")
    asked = []
    monkeypatch.setattr(sources, "_get", serve({"https://api.stlouisfed.org/": json.dumps(API).encode()}, asked))
    text = sources.fred_series("SOFR", tmp_path)
    assert asked == ["https://api.stlouisfed.org/fred/series/observations?series_id=SOFR&api_key=abc123&file_type=json"]
    assert text.startswith("observation_date,SOFR\n2026-12-16,4.18")
    assert (tmp_path / "fred" / "SOFR.csv").read_text(encoding="utf-8") == text
    assert "abc123" not in text


def test_a_failing_api_falls_back_to_the_graph_download(tmp_path, monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "abc123")
    monkeypatch.setattr(sources.time, "sleep", lambda seconds: None)
    answers = {"https://api.stlouisfed.org/": urllib.error.HTTPError("x", 400, "Bad Request", {}, io.BytesIO()), "https://fred.stlouisfed.org/": GRAPH}
    monkeypatch.setattr(sources, "_get", serve(answers))
    assert sources.fred_series("SOFR", tmp_path) == GRAPH.decode()


def test_without_a_key_the_graph_download_is_used(tmp_path, monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(sources.time, "sleep", lambda seconds: None)
    asked = []
    monkeypatch.setattr(sources, "_get", serve({"https://fred.stlouisfed.org/": GRAPH}, asked))
    assert sources.fred_series("SOFR", tmp_path) == GRAPH.decode()
    assert asked == ["https://fred.stlouisfed.org/graph/fredgraph.csv?id=SOFR"]
    asked.clear()
    assert sources.fred_series("SOFR", tmp_path) == GRAPH.decode()  # from the cache
    assert asked == []


def test_a_page_instead_of_a_file_is_not_cached_and_both_problems_are_named(tmp_path, monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "abc123")
    answers = {"https://api.stlouisfed.org/": urllib.error.URLError("timed out at api_key=abc123"), "https://fred.stlouisfed.org/": PAGE}
    monkeypatch.setattr(sources, "_get", serve(answers))
    with pytest.raises(OSError) as caught:
        sources.fred_series("SOFR", tmp_path)
    message = str(caught.value)
    assert "Could not download SOFR from FRED" in message
    assert "FRED's API:" in message and "abc123" not in message
    assert "FRED's graph download: sent something other than a FRED file" in message
    assert not (tmp_path / "fred" / "SOFR.csv").exists()


class Answer(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_a_busy_server_or_a_timeout_is_tried_again(monkeypatch):
    monkeypatch.setattr(sources.time, "sleep", lambda seconds: None)
    replies = [urllib.error.HTTPError("x", 503, "Busy", {}, io.BytesIO()), TimeoutError("The read operation timed out"), Answer(b"ok")]

    def urlopen(request, timeout, context):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(sources.urllib.request, "urlopen", urlopen)
    assert sources._get("https://example.org", "x", "*/*", 3, 0, 1) == b"ok"


def test_the_last_timeout_is_raised_and_a_wrong_answer_is_final(monkeypatch):
    monkeypatch.setattr(sources.time, "sleep", lambda seconds: None)
    calls = []

    def slow(request, timeout, context):
        calls.append(1)
        raise TimeoutError("The read operation timed out")

    monkeypatch.setattr(sources.urllib.request, "urlopen", slow)
    with pytest.raises(TimeoutError):
        sources._get("https://example.org", "x", "*/*", 3, 0, 1)
    assert len(calls) == 3

    calls.clear()

    def missing(request, timeout, context):
        calls.append(1)
        raise urllib.error.HTTPError("x", 404, "Not Found", {}, io.BytesIO())

    monkeypatch.setattr(sources.urllib.request, "urlopen", missing)
    with pytest.raises(urllib.error.HTTPError):
        sources._get("https://example.org", "x", "*/*", 3, 0, 1)
    assert len(calls) == 1
