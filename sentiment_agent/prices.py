"""Daily price bars, bar-close times in UTC, and support/resistance levels."""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd
import yfinance as yf

from .config import ASSETS, EXCHANGES

log = logging.getLogger(__name__)


def fill_last_close(d: pd.DataFrame, quote: dict, tz: str) -> pd.DataFrame:
    """Overnight, Yahoo lists the finished day with a volume but no prices. Its quote has the official close."""
    d, day = d.copy(), d.index[-1]
    when = quote.get("regularMarketTime")
    when = pd.Timestamp(when, unit="s", tz="UTC") if isinstance(when, (int, float)) else pd.Timestamp(when) if when else None
    if when is not None and when.tz_convert(tz).date() == day.date():
        d.loc[day, ["high", "low", "close"]] = [quote.get(k) for k in ("regularMarketDayHigh", "regularMarketDayLow", "regularMarketPrice")]
    return d


def load(period: str = "2y", now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Long table of completed daily bars. `close_utc` is the moment each close became known."""
    now = now or pd.Timestamp.now("UTC")
    raw = yf.download([a.ticker for a in ASSETS], period=period, auto_adjust=True, group_by="ticker", progress=False)
    frames = []
    for a in ASSETS:
        ex = EXCHANGES[a.exchange]
        d = raw[a.ticker].rename(columns=str.lower)[["high", "low", "close", "volume"]].dropna(how="all")
        if len(d) and np.isnan(d.close.iloc[-1]):
            ticker = yf.Ticker(a.ticker)
            ticker.history(period="5d")  # fills history_metadata
            d = fill_last_close(d, ticker.history_metadata, ex.tz)
            if np.isnan(d.close.iloc[-1]):
                log.warning("%s: no price yet for %s", a.ticker, d.index[-1].date())
        d = d.dropna()
        if d.empty:
            raise RuntimeError(f"No price data for {a.ticker}")
        dates = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
        d["close_utc"] = (dates + pd.Timedelta(ex.close + ":00")).tz_localize(ex.tz).tz_convert("UTC")
        d["date"], d["ticker"], d["exchange"] = dates, a.ticker, a.exchange
        frames.append(d[d.close_utc <= now])  # a bar still trading is not a close
    return pd.concat(frames, ignore_index=True)


def assign_bar(ts: pd.Series, closes: pd.Series) -> np.ndarray:
    """Index of the first bar closing at or after each timestamp; len(closes) if none has yet.

    So a post at 20:00 on Friday belongs to Monday's bar, and can only help predict Tuesday.
    """
    return np.searchsorted(pd.DatetimeIndex(closes).as_unit("ns").asi8, pd.DatetimeIndex(ts).as_unit("ns").asi8, side="left")


def atr(d: pd.DataFrame, n: int = 14) -> float:
    prev = d.close.shift()
    tr = pd.concat([d.high - d.low, (d.high - prev).abs(), (d.low - prev).abs()], axis=1).max(axis=1)
    return float(tr.tail(n).mean())


def levels(d: pd.DataFrame, lookback: int = 120, wing: int = 3) -> dict:
    """Nearest support and resistance from swing highs/lows, merged when within half an ATR."""
    d = d.tail(lookback)
    price, tol = float(d.close.iloc[-1]), atr(d) / 2
    w = 2 * wing + 1
    highs = d.high[d.high == d.high.rolling(w, center=True).max()]
    lows = d.low[d.low == d.low.rolling(w, center=True).min()]
    clusters: list[list[float]] = []
    for p in sorted([*highs, *lows]):
        if clusters and p - np.mean(clusters[-1]) <= tol:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    pts = [(float(np.mean(c)), len(c)) for c in clusters]
    below, above = [p for p in pts if p[0] < price], [p for p in pts if p[0] > price]
    s, r = (below[-1] if below else None), (above[0] if above else None)
    return {"support": s and s[0], "support_touches": s and s[1],
            "resistance": r and r[0], "resistance_touches": r and r[1]}


def quoted_prices(text: str, price: float, currency: str) -> list[float]:
    """Price levels people name in posts, kept only within 25% of the current price."""
    if currency == "KRW":
        found = [float(a) * 1e4 + float(b or 0) * 1e3 for a, b in re.findall(r"(\d+(?:\.\d+)?)만\s?(?:(\d)천)?", text)]
        found += [float(x.replace(",", "")) for x in re.findall(r"\d{2,3},\d{3}(?:,\d{3})?", text)]
    else:
        found = [float(x) for x in re.findall(r"(?<![\d.])(\d{1,4}(?:\.\d+)?)\s?(?:蚊|港元|港幣)", text)]  # bare 元 is usually yuan
    return [p for p in found if abs(p / price - 1) <= 0.25 and p != price]
