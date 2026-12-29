"""Asset news: Exa first, then Tavily. `direct` uses Google News RSS so tests need no key."""
from __future__ import annotations

import logging
import os
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime

import pandas as pd
import requests

from .config import ASSETS, EXCHANGES, Asset
from .fetch import fetch_pages
from .social import mentions

log = logging.getLogger(__name__)
CHUNK = 10  # days per query: spreads results over the window instead of clustering on today


def provider(backend: str) -> str:
    if backend == "direct":
        return "google_news_rss"
    if os.getenv("EXA_API_KEY"):
        return "exa"
    if os.getenv("TAVILY_API_KEY"):
        return "tavily"
    raise SystemExit("Set EXA_API_KEY or TAVILY_API_KEY in .env, or use --backend direct.")


def _exa(a: Asset, start, end) -> list[dict]:
    r = requests.post("https://api.exa.ai/search", timeout=30, headers={"x-api-key": os.environ["EXA_API_KEY"]}, json={
        "query": f"{a.news_query} {a.name} stock", "category": "news", "numResults": 25,
        "startPublishedDate": start.isoformat(), "endPublishedDate": end.isoformat(),
        "contents": {"highlights": True}})
    r.raise_for_status()
    return [dict(ts=i.get("publishedDate"), title=i.get("title") or "", snippet=" ".join(i.get("highlights") or []),
                 url=i["url"]) for i in r.json()["results"]]


def _tavily(a: Asset, start, end) -> list[dict]:
    r = requests.post("https://api.tavily.com/search", timeout=30,
                      headers={"Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"}, json={
                          "query": f"{a.news_query} {a.name} stock", "topic": "news", "max_results": 20,
                          "start_date": f"{start:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}"})
    r.raise_for_status()
    return [dict(ts=i.get("published_date"), title=i.get("title") or "", snippet=i.get("content") or "", url=i["url"])
            for i in r.json()["results"]]


def _rss(a: Asset, start, end) -> list[dict]:
    loc = {"zh": "hl=zh-HK&gl=HK&ceid=HK:zh-Hant", "ko": "hl=ko&gl=KR&ceid=KR:ko"}[EXCHANGES[a.exchange].lang]
    q = requests.utils.quote(f"{a.news_query} after:{start:%Y-%m-%d} before:{end + pd.Timedelta(days=1):%Y-%m-%d}")
    page = fetch_pages([{"url": f"https://news.google.com/rss/search?q={q}&{loc}", "meta": {}, "pause": 1}], "direct")
    if not page:
        return []
    # Google puts the outlet at the end of the title ("... - 매일경제").
    return [dict(ts=parsedate_to_datetime(i.findtext("pubDate")), title=i.findtext("title").rsplit(" - ", 1)[0],
                 snippet="", url=i.findtext("link")) for i in ET.fromstring(page[0]["body"]).iter("item")]


def end_of_day(ts: pd.Series) -> pd.Series:
    """Move date-only stamps (exact midnight) to the end of that day.

    Read literally, "29 Dec 00:00" would let a story written after the close count as known before it.
    """
    return ts.where(ts != ts.dt.normalize(), ts + pd.Timedelta(hours=23, minutes=59))


def collect(days: int, backend: str) -> pd.DataFrame:
    name = provider(backend)
    fn = {"exa": _exa, "tavily": _tavily, "google_news_rss": _rss}[name]
    now = pd.Timestamp.now("UTC")
    edges = [now - pd.Timedelta(days=d) for d in range(0, days, CHUNK)]
    jobs = [(a, end - pd.Timedelta(days=CHUNK), end) for a in ASSETS for end in edges]

    def one(job):
        a, start, end = job
        try:
            return [{**i, "ticker": a.ticker} for i in fn(a, start, end)]
        except requests.RequestException as e:
            log.warning("news %s %s: %s", name, a.ticker, type(e).__name__)
            return []

    with ThreadPoolExecutor(2) as pool:
        rows = [r for part in pool.map(one, jobs) for r in part]
    df = pd.DataFrame(rows, columns=["ticker", "ts", "title", "snippet", "url"])
    if df.empty:
        raise RuntimeError(f"No news returned by {name}")
    # Undated articles cannot be aligned with a price bar without risking look-ahead.
    df["ts_utc"] = pd.to_datetime(df.pop("ts"), utc=True, errors="coerce", format="mixed")
    df["text"] = (df.title + " " + df.snippet).str.strip()
    by_ticker = {a.ticker: a for a in ASSETS}
    keep = pd.Series([mentions(by_ticker[t], x) for t, x in zip(df.ticker, df.text)], index=df.index)
    df = df[keep & df.ts_utc.between(now - pd.Timedelta(days=days), now)]
    df["ts_utc"] = end_of_day(df.ts_utc)
    df["provider"] = name
    return df.drop_duplicates(["ticker", "title"]).sort_values("ts_utc").reset_index(drop=True)
