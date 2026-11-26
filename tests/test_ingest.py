"""Tests for data/ingest.fetch_prices with yfinance mocked out (no network)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from portfolio_opt.data import ingest
from portfolio_opt.db.repository import PRICE_COLUMNS

FIELDS = ["Adj Close", "Close", "High", "Low", "Open", "Volume"]


def fake_yf_frame(tickers: list[str], dates: list[str], nan_tickers=()) -> pd.DataFrame:
    """Mimic ``yf.download(..., auto_adjust=False)``: columns (Price, Ticker), index Date."""
    index = pd.DatetimeIndex(pd.to_datetime(dates), name="Date")
    columns = pd.MultiIndex.from_product([FIELDS, tickers], names=["Price", "Ticker"])
    values = np.arange(1, len(index) * len(columns) + 1, dtype=float).reshape(len(index), -1)
    raw = pd.DataFrame(values, index=index, columns=columns)
    for ticker in nan_tickers:
        raw.loc[:, (slice(None), ticker)] = np.nan
    return raw


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch) -> None:
    monkeypatch.setattr(ingest.time, "sleep", lambda _: None)


def test_reshapes_to_long_schema(monkeypatch) -> None:
    raw = fake_yf_frame(["MSFT", "AAPL"], ["2024-01-03", "2024-01-02"])
    monkeypatch.setattr(ingest, "_download", lambda *a: raw)

    df = ingest.fetch_prices(["AAPL", "MSFT"], date(2024, 1, 2), date(2024, 1, 3))

    assert list(df.columns) == PRICE_COLUMNS
    assert len(df) == 4
    assert all(type(d) is date for d in df["date"])
    assert list(zip(df["date"], df["ticker"], strict=True)) == [
        (date(2024, 1, 2), "AAPL"),
        (date(2024, 1, 2), "MSFT"),
        (date(2024, 1, 3), "AAPL"),
        (date(2024, 1, 3), "MSFT"),
    ]
    # Field mapping: compare one cell against the raw frame.
    expected = raw.loc[pd.Timestamp("2024-01-02"), ("Adj Close", "AAPL")]
    assert df.loc[0, "adj_close"] == expected


def test_end_is_made_inclusive(monkeypatch) -> None:
    calls = []

    def fake_download(tickers, start, end):
        calls.append((start, end))
        return fake_yf_frame(tickers, ["2024-01-02"])

    monkeypatch.setattr(ingest, "_download", fake_download)
    ingest.fetch_prices(["AAPL"], date(2024, 1, 2), date(2024, 1, 5))
    # fetch_prices passes the inclusive end; _download adds the +1 day for yfinance.
    assert calls == [(date(2024, 1, 2), date(2024, 1, 5))]


def test_download_passes_exclusive_end_to_yfinance(monkeypatch) -> None:
    captured = {}

    def fake_yf_download(tickers, **kwargs):
        captured.update(kwargs)
        return pd.DataFrame()

    monkeypatch.setattr(ingest.yf, "download", fake_yf_download)
    ingest._download(["AAPL"], date(2024, 1, 2), date(2024, 1, 5))
    assert captured["end"] == "2024-01-06"
    assert captured["auto_adjust"] is False


def test_drops_rows_without_adj_close(monkeypatch) -> None:
    raw = fake_yf_frame(["AAPL", "NEWCO"], ["2024-01-02", "2024-01-03"])
    raw.loc[pd.Timestamp("2024-01-02"), (slice(None), "NEWCO")] = np.nan  # not listed yet
    monkeypatch.setattr(ingest, "_download", lambda *a: raw)

    df = ingest.fetch_prices(["AAPL", "NEWCO"], date(2024, 1, 2), date(2024, 1, 3))

    assert len(df) == 3
    assert df["adj_close"].notna().all()


def test_retries_when_a_ticker_fails_then_succeeds(monkeypatch) -> None:
    responses = iter(
        [
            fake_yf_frame(["AAPL", "MSFT"], ["2024-01-02"], nan_tickers=["MSFT"]),
            fake_yf_frame(["AAPL", "MSFT"], ["2024-01-02"]),
        ]
    )
    monkeypatch.setattr(ingest, "_download", lambda *a: next(responses))

    df = ingest.fetch_prices(["AAPL", "MSFT"], date(2024, 1, 2), date(2024, 1, 2))

    assert set(df["ticker"]) == {"AAPL", "MSFT"}


def test_returns_partial_data_after_last_attempt(monkeypatch) -> None:
    """A ticker that never arrives is left for validate_prices to reject by name."""
    calls = []

    def fake_download(*a):
        calls.append(1)
        return fake_yf_frame(["AAPL", "BAD"], ["2024-01-02"], nan_tickers=["BAD"])

    monkeypatch.setattr(ingest, "_download", fake_download)
    df = ingest.fetch_prices(["AAPL", "BAD"], date(2024, 1, 2), date(2024, 1, 2))

    assert len(calls) == ingest.MAX_ATTEMPTS
    assert set(df["ticker"]) == {"AAPL"}


def test_raises_when_everything_is_empty(monkeypatch) -> None:
    monkeypatch.setattr(ingest, "_download", lambda *a: pd.DataFrame())
    with pytest.raises(RuntimeError, match="no prices"):
        ingest.fetch_prices(["AAPL"], date(2024, 1, 2), date(2024, 1, 3))


def test_rejects_start_after_end() -> None:
    with pytest.raises(ValueError, match="after end"):
        ingest.fetch_prices(["AAPL"], date(2024, 1, 3), date(2024, 1, 2))


def test_end_defaults_to_today(monkeypatch) -> None:
    calls = []

    def fake_download(tickers, start, end):
        calls.append(end)
        return fake_yf_frame(tickers, [str(date.today() - timedelta(days=1))])

    monkeypatch.setattr(ingest, "_download", fake_download)
    ingest.fetch_prices(["AAPL"], date.today() - timedelta(days=3))
    assert calls == [date.today()]
