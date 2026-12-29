"""Social posts from Naver, LIHKG, ETNet and Telegram, in one UTC-aligned table."""
from __future__ import annotations

import hashlib
import html
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import pandas as pd
from bs4 import BeautifulSoup

from .config import ASSETS, EXCHANGES, Asset
from .fetch import fetch_lihkg_actor, fetch_pages

log = logging.getLogger(__name__)

COLUMNS = ["ticker", "source", "post_id", "ts_utc", "text", "likes", "dislikes", "replies", "views",
           "reposts", "followers", "author", "verified_holder", "weight", "url"]
NAVER_API = ("https://m.stock.naver.com/front-api/discussion/list"
             "?discussionType=domesticStock&itemCode={code}&pageSize=50")
LIHKG_API = "https://lihkg.com/api_v2/thread/search?q={q}&page=1&count=30&sort=desc_create_time&type=thread"
ETNET = "https://www.etnet.com.hk/www/tc/stocks/realtime/"
TELEGRAM = "https://t.me/s/{channel}?q={q}"
NAVER_PAGES_PER_DAY = 3
NAVER_LADDER = 50_000  # ids; Naver issues roughly 35-40k a day across all boards


def _anon(name) -> str | None:
    """Authors are stored as a short hash: enough to count people, not to identify them."""
    return hashlib.sha256(str(name).encode()).hexdigest()[:12] if name else None


def _count(s) -> float | None:
    """'12.3K' -> 12300"""
    m = re.fullmatch(r"([\d.,]+)\s*([KMB]?)", str(s or "").strip())
    return float(m[1].replace(",", "")) * {"": 1, "K": 1e3, "M": 1e6, "B": 1e9}[m[2]] if m else None


def mentions(asset: Asset, text: str) -> bool:
    t = text.lower()
    for k in (k.lower() for k in asset.keywords):
        # Latin and numeric keywords need word edges ("byd" must not match "standbyday")
        if k.isascii():
            if re.search(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9])", t):
                return True
        elif k in t:
            return True
    return False


# ---------------------------------------------------------------- parsers

def parse_naver(body: str, ticker: str) -> tuple[list[dict], int]:
    """Returns rows and the span of global post ids the page covers (used for volume estimates)."""
    posts = json.loads(body)["result"]["posts"]
    rows = []
    for p in posts:
        text = f"{p.get('title') or ''} {p.get('contentSwReplacedButImg') or ''}"
        rows.append(dict(
            ticker=ticker, source="naver", post_id=str(p["id"]),
            ts_utc=pd.Timestamp(p["writtenAt"], tz="Asia/Seoul").tz_convert("UTC"),
            text=re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text))).strip(), likes=p.get("recommendCount"),
            dislikes=p.get("notRecommendCount"), views=p.get("viewCount"),
            author=_anon((p.get("writer") or {}).get("profileId")),
            verified_holder=bool(p.get("isHolderVerified")),
            url=f"https://m.stock.naver.com/domestic/stock/{p['itemCode']}/discuss/{p['id']}"))
    ids = [int(p["id"]) for p in posts]
    return rows, (max(ids) - min(ids) if ids else 0)


def parse_lihkg(body: str, ticker: str) -> list[dict]:
    d = json.loads(body)
    if not d.get("success"):
        return []
    return [dict(ticker=ticker, source="lihkg", post_id=str(i["thread_id"]),
                 ts_utc=pd.Timestamp(i["create_time"], unit="s", tz="UTC"), text=i["title"],
                 likes=i.get("like_count"), dislikes=i.get("dislike_count"), replies=i.get("no_of_reply"),
                 author=_anon((i.get("user") or {}).get("user_id")),
                 url=f"https://lihkg.com/thread/{i['thread_id']}") for i in d["response"]["items"]]


def parse_lihkg_actor(items: list[dict], ticker: str) -> list[dict]:
    return [dict(ticker=ticker, source="lihkg", post_id=str(i["thread_id"]),
                 ts_utc=pd.to_datetime(i["created_at"], utc=True), text=i["title"],
                 likes=i.get("like_count"), dislikes=i.get("dislike_count"), replies=i.get("reply_count"),
                 author=_anon(i.get("author")), url=i.get("thread_url"))
            for i in items if i.get("thread_id") and i.get("title") and i.get("created_at")]


def parse_etnet_list(body: str) -> list[tuple[pd.Timestamp, str, str]]:
    """(published, article id, title) for each commentary piece ETNet files under a stock."""
    out = []
    for box in BeautifulSoup(body, "html.parser").select(".DivArticleList"):
        when, link = box.select_one(".date"), box.select_one('a[href*="commentary_detail"]')
        if when and link:
            ts = pd.to_datetime(when.get_text(strip=True), format="%d/%m/%Y %H:%M").tz_localize("Asia/Hong_Kong")
            newsid = re.search(r"newsid=(\w+)", link["href"])[1]
            out.append((ts.tz_convert("UTC"), newsid, link.get_text(" ", strip=True)))
    return out


def parse_etnet_article(body: str) -> str:
    e = BeautifulSoup(body, "html.parser").select_one("#NewsContent")
    return e.get_text(" ", strip=True) if e else ""


def parse_telegram(body: str, ticker: str) -> list[dict]:
    soup = BeautifulSoup(body, "html.parser")
    subs = None
    for c in soup.select(".tgme_channel_info_counter"):
        if "subscriber" in c.get_text():
            subs = _count(c.select_one(".counter_value").get_text())
    rows = []
    for m in soup.select(".tgme_widget_message[data-post]"):
        text, when = m.select_one(".js-message_text"), m.select_one("time.time[datetime]")
        if not (text and when):
            continue
        views = m.select_one(".tgme_widget_message_views")
        likes = sum(_count(re.sub(r"[^\d.,KMB]", "", r.get_text())) or 0 for r in m.select(".tgme_reaction"))
        rows.append(dict(ticker=ticker, source="telegram", post_id=m["data-post"],
                         ts_utc=pd.to_datetime(when["datetime"], utc=True), text=text.get_text(" ", strip=True),
                         likes=likes, views=_count(views.get_text()) if views else None, followers=subs,
                         author=m["data-post"].split("/")[0], url=f"https://t.me/{m['data-post']}"))
    return rows


# ---------------------------------------------------------------- collectors

def collect_naver(assets: list[Asset], since: pd.Timestamp, backend: str) -> list[dict]:
    """Sample each board evenly over time.

    Samsung's board gets thousands of posts a day, so newest-first paging never gets
    past today. Post ids are global and increasing, and the API's `offset` accepts any
    id, so we jump to evenly spaced ids. Each page also shows how dense the board is at
    that point, which gives an unbiased mention estimate: weight = stratum / span.
    """
    if not assets:
        return []
    now = pd.Timestamp.now("UTC")
    days = max((now - since).days, 1)
    board = NAVER_API.format(code="005930")  # busiest board = most precise clock
    probe = fetch_pages([{"url": board, "meta": {}}], backend)
    if not probe:
        raise RuntimeError("Naver discussion API did not respond")
    newest = max(int(r["post_id"]) for r in parse_naver(probe[0]["body"], "")[0])
    # Which id was current at `since`? Read the clock at a ladder of older ids.
    ladder = [{"url": f"{board}&offset=-{newest - k * NAVER_LADDER}", "meta": {}} for k in range(1, days + 10)]
    seen = [r for p in fetch_pages(ladder, backend) for r in parse_naver(p["body"], "")[0]]
    older = [int(r["post_id"]) for r in seen if r["ts_utc"] < since]
    oldest = max(older) if older else min(int(r["post_id"]) for r in seen)
    n = days * NAVER_PAGES_PER_DAY
    step = max((newest - oldest) // n, 1)
    jobs = [{"url": NAVER_API.format(code=a.code) + f"&offset=-{newest + 1 - i * step}",
             "meta": {"ticker": a.ticker}} for a in assets for i in range(n)]
    rows = []
    for page in fetch_pages(jobs, backend):
        got, span = parse_naver(page["body"], page["meta"]["ticker"])
        for r in got:
            r["weight"] = max(step / span, 1.0) if span else 1.0
        rows += got
    return rows


def collect_lihkg(assets: list[Asset], since: pd.Timestamp, backend: str) -> list[dict]:
    if backend == "apify":
        # One run for all keywords; clean() keeps a thread only for the assets it names.
        items = fetch_lihkg_actor([q for a in assets for q in a.words], (pd.Timestamp.now("UTC") - since).days)
        return [r for a in assets for r in parse_lihkg_actor(items, a.ticker)]
    jobs = [{"url": LIHKG_API.format(q=quote(q)), "meta": {"ticker": a.ticker}, "pause": 8, "waits": (0,)}
            for a in assets for q in a.words]  # LIHKG rate-limits quickly; one page spans 60+ days
    return [r for page in fetch_pages(jobs, backend, workers=1) for r in parse_lihkg(page["body"], page["meta"]["ticker"])]


def collect_etnet(assets: list[Asset], since: pd.Timestamp, backend: str) -> list[dict]:
    """Columnists' commentary on each stock: list pages first, then each article once."""
    pages = max(1, -(-(pd.Timestamp.now("UTC") - since).days // 25))  # a page of 20 spans about a month
    lists = [{"url": f"{ETNET}quote_commentary.php?page={p}&code={int(a.code)}", "meta": {"ticker": a.ticker}}
             for a in assets for p in range(1, pages + 1)]
    items = {(page["meta"]["ticker"], newsid): (ts, title)
             for page in fetch_pages(lists, backend, gentle=True) for ts, newsid, title in parse_etnet_list(page["body"]) if ts >= since}
    code = {t: int(t.split(".")[0]) for t, _ in items}
    first = {newsid: t for t, newsid in items}  # one article can be filed under several stocks
    url = {n: f"{ETNET}quote_commentary_detail.php?newsid={n}&page=1&code={code[t]}" for n, t in first.items()}
    texts = {p["meta"]["newsid"]: parse_etnet_article(p["body"])
             for p in fetch_pages([{"url": u, "meta": {"newsid": n}} for n, u in url.items()], backend, gentle=True)}
    return [dict(ticker=t, source="etnet", post_id=n, ts_utc=ts, text=f"{title}。{texts.get(n, '')}",
                 author=_anon(title.split("》")[0]), url=url[n]) for (t, n), (ts, title) in items.items()]


def collect_telegram(assets: list[Asset], since: pd.Timestamp, backend: str, max_depth: int = 8) -> list[dict]:
    """Search each channel's public preview per asset, following older pages until `since`."""
    jobs = [{"url": TELEGRAM.format(channel=c, q=quote(q)), "meta": {"ticker": a.ticker, "base": c, "q": q}}
            for a in assets for c in EXCHANGES[a.exchange].telegram for q in a.search]
    rows = []
    for _ in range(max_depth):
        following = []
        for page in fetch_pages(jobs, backend):
            got = parse_telegram(page["body"], page["meta"]["ticker"])
            rows += got
            if got and min(r["ts_utc"] for r in got) > since:
                oldest = min(int(r["post_id"].split("/")[1]) for r in got)
                m = page["meta"]
                following.append({"url": TELEGRAM.format(channel=m["base"], q=quote(m["q"])) + f"&before={oldest}",
                                  "meta": m})
        if not following:
            break
        jobs = following
    return rows


def collect(days: int, backend: str) -> pd.DataFrame:
    since = pd.Timestamp.now("UTC") - pd.Timedelta(days=days)
    by_ex = {e: [a for a in ASSETS if a.exchange == e] for e in EXCHANGES}
    with ThreadPoolExecutor(4) as pool:
        parts = [pool.submit(collect_naver, by_ex["KRX"], since, backend),
                 pool.submit(collect_lihkg, by_ex["HKEX"], since, backend),
                 pool.submit(collect_etnet, by_ex["HKEX"], since, backend),
                 pool.submit(collect_telegram, ASSETS, since, backend)]
        rows = [r for part in parts for r in part.result()]
    return clean(rows, since)


def clean(rows: list[dict], since: pd.Timestamp) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    if df.empty:
        raise RuntimeError("No social posts collected")
    df["weight"] = df["weight"].fillna(1.0).astype(float)
    df["verified_holder"] = df["verified_holder"].eq(True)
    by_ticker = {a.ticker: a for a in ASSETS}
    # A Naver board is about its stock by construction; everything else must name it.
    relevant = [s == "naver" or mentions(by_ticker[t], x) for s, t, x in zip(df.source, df.ticker, df.text)]
    df = df[relevant]
    df = df[(df.ts_utc >= since) & df.text.str.strip().astype(bool)]
    # Same post reached twice, then the same text spammed by one author.
    df = df.drop_duplicates(["ticker", "source", "post_id"]).drop_duplicates(["ticker", "author", "text"])
    return df.sort_values("ts_utc").reset_index(drop=True)
