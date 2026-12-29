import json

import numpy as np
import pandas as pd
import pytest

from sentiment_agent import model, news, prices, report, sentiment, social
from sentiment_agent.__main__ import settle
from sentiment_agent.config import ASSETS

A = {a.ticker: a for a in ASSETS}


def utc(s):
    return pd.Timestamp(s, tz="UTC")


@pytest.mark.parametrize("text,sign", [
    ("삼성전자 급등 신고가", 1), ("폭락이다 손절", -1), ("騰訊大漲創新高", 1), ("比亚迪暴跌", -1),
    ("안 오른다", -1), ("未能突破", -1), ("상승불가", -1), ("악재 해소", 1), ("Tencent shares surge", 1), ("점심 뭐 먹지", 0)])
def test_sentiment_direction(text, sign):
    assert np.sign(sentiment.score(text)) == sign


def test_roundups_are_scored_per_asset():
    t = "恒指大涨。腾讯跌3.3%，网易涨2%；小米创新高"
    assert sentiment.score_about(t, A["0700.HK"].keywords) < 0 < sentiment.score_about(t, A["1810.HK"].keywords)


def test_position():
    assert sentiment.position("어제 샀다", "ko") == 1
    assert sentiment.position("今日沽出", "zh") == -1
    assert sentiment.position("hello", "ko") == 0


def test_mentions_uses_word_edges_for_latin():
    assert social.mentions(A["1211.HK"], "New BYD car")
    assert not social.mentions(A["1211.HK"], "standbyday")
    assert social.mentions(A["0700.HK"], "增持騰訊")


def test_naver_times_become_utc_and_authors_are_hashed():
    body = json.dumps({"result": {"posts": [
        {"id": "20", "writtenAt": "2026-12-28T09:00:00", "title": "a", "itemCode": "005930", "writer": {"profileId": "secret"}},
        {"id": "10", "writtenAt": "2026-12-28T08:00:00", "title": "b", "itemCode": "005930", "writer": None}]}})
    rows, span = social.parse_naver(body, "005930.KS")
    assert rows[0]["ts_utc"] == utc("2026-12-28 00:00") and span == 10
    assert "secret" not in str(rows[0])


def test_telegram_parser():
    html = """<div class="tgme_channel_info_counter"><span class="counter_value">12.5K</span> <span>subscribers</span></div>
    <div class="tgme_widget_message" data-post="chan/7"><div class="js-message_text">騰訊 升</div>
    <span class="tgme_widget_message_views">1.2K</span><time class="time" datetime="2026-12-28T10:00:00+08:00"></time></div>"""
    r = social.parse_telegram(html, "0700.HK")[0]
    assert (r["followers"], r["views"], r["ts_utc"]) == (12500, 1200, utc("2026-12-28 02:00"))


def test_etnet_parser():
    html = """<div class="DivArticleList dotLine"><p class="date">29/12/2026 08:13</p>
    <p><a href="quote_commentary_detail.php?newsid=2026122916&amp;page=1">《專欄－甲》騰訊回購</a></p></div>"""
    assert social.parse_etnet_list(html) == [(utc("2026-12-29 00:13"), "2026122916", "《專欄－甲》騰訊回購")]
    assert social.parse_etnet_article('<div id="NewsContent"><p>內容</p></div>') == "內容"


def test_posts_after_close_go_to_next_bar():
    closes = pd.Series([utc("2026-12-24 06:30"), utc("2026-12-28 06:30")])
    ts = pd.Series([utc("2026-12-24 06:30"), utc("2026-12-24 06:31"), utc("2026-12-28 07:00")])
    assert prices.assign_bar(ts, closes).tolist() == [0, 1, 2]


def test_date_only_news_counts_after_that_days_close():
    ts = pd.Series([utc("2026-12-29"), utc("2026-12-29 06:43")])
    assert news.end_of_day(ts).tolist() == [utc("2026-12-29 23:59"), utc("2026-12-29 06:43")]


def test_missing_last_close_comes_from_the_same_days_quote():
    nan = float("nan")
    d = pd.DataFrame({"high": [2, nan], "low": [1, nan], "close": [1.5, nan], "volume": [9, 9]}, index=pd.to_datetime(["2026-12-28", "2026-12-29"]))
    q = {"regularMarketTime": utc("2026-12-29 08:08").timestamp(), "regularMarketPrice": 3, "regularMarketDayHigh": 4, "regularMarketDayLow": 2}
    assert prices.fill_last_close(d, q, "Asia/Hong_Kong").close.iloc[-1] == 3
    assert np.isnan(prices.fill_last_close(d, {**q, "regularMarketTime": utc("2026-12-28 08:08").timestamp()}, "Asia/Hong_Kong").close.iloc[-1])


def test_quoted_prices():
    assert prices.quoted_prices("20만 간다 18만5천", 180000, "KRW") == [200000, 185000]
    assert prices.quoted_prices("目標 60蚊, 9999元", 55, "HKD") == [60]


def test_levels_bracket_price():
    x = np.arange(120)
    c = 100 + 5 * np.sin(x / 4)
    lv = prices.levels(pd.DataFrame({"high": c + 1, "low": c - 1, "close": c}))
    assert lv["support"] < c[-1] < lv["resistance"]


def fake(seed=0, signal=0.0, n=160):
    """Random-walk tickers; with `signal`, today's posts foretell tomorrow's return."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-01-01", periods=n)
    bars, posts = [], []
    for t in list(A)[:6]:
        mood = rng.choice([-1, 1], n)
        r = 0.01 * rng.standard_normal(n)
        r[1:] += signal * mood[:-1]
        c = 100 * np.exp(np.cumsum(r))
        close = pd.DatetimeIndex(dates + pd.Timedelta(hours=8)).tz_localize("UTC")
        bars.append(pd.DataFrame(dict(date=dates, ticker=t, exchange="HKEX", open=c, high=c * 1.01, low=c * .99, close=c,
                                      volume=rng.integers(1e5, 2e5, n), close_utc=close)))
        for i in range(n):
            posts += [dict(ticker=t, source="lihkg", ts_utc=close[i] - pd.Timedelta(hours=k + 1), score=.5 * mood[i], weight=1.) for k in range(8)]
    empty = pd.DataFrame({"ticker": [], "ts_utc": pd.DatetimeIndex([], tz="UTC"), "score": []})
    return pd.concat(bars, ignore_index=True), pd.DataFrame(posts), empty, utc(dates[90])


def walk(bars, posts, news, start):
    feat = model.sentiment_features(model.price_features(bars), posts, news, start)
    return feat, model.walk_forward(feat)


def test_planted_signal_is_found_and_noise_is_not():
    ev = model.evaluate(walk(*fake(signal=0.01))[1])
    assert ev["sentiment_lo"] > 0 and ev["models"][2]["hit_lo"] > 50
    assert model.evaluate(walk(*fake(signal=0.0))[1])["sentiment_lo"] <= 0


def test_no_lookahead():
    """Changing the future must not change any earlier prediction."""
    bars, posts, news, start = fake(signal=0.01)
    cut = bars.date.unique()[130]
    _, before = walk(bars, posts, news, start)
    b2, p2 = bars.copy(), posts.copy()
    late = b2.date > cut
    b2.loc[late, ["open", "high", "low", "close"]] *= 1.5
    p2.loc[p2.ts_utc > b2[b2.date == cut].close_utc.iloc[0], "score"] *= -1
    _, after = walk(b2, p2, news, start)
    x, y = (w[w.date <= cut].sort_values(["date", "ticker"]) for w in (before, after))
    assert len(x) > 50
    np.testing.assert_allclose(x.pred_full, y.pred_full)
    np.testing.assert_allclose(x.half_width, y.half_width)


def test_settle_uses_first_later_close():
    bars = pd.DataFrame({"ticker": "0700.HK", "date": pd.to_datetime(["2026-12-24", "2026-12-28", "2026-12-29"]), "close": [100., 110., 50.]})
    bars["close_utc"] = (bars.date + pd.Timedelta(hours=8)).dt.tz_localize("UTC")
    p = pd.DataFrame([dict(ticker="0700.HK", date=pd.Timestamp("2026-12-24"), close=100., pred_price=105., lo=90., hi=108., made_at="2026-12-24T09:00Z")])
    r = settle(p, bars).iloc[0]
    assert r.actual == pytest.approx(110) and r.direction_right and not r.in_range
    assert settle(p.assign(made_at="2026-12-28T09:00Z"), bars).empty  # made after the close it "predicts"


def test_report_escapes_scraped_text(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "OUTPUT", tmp_path)
    feat, wf = walk(*fake())
    a = {"ticker": "0700.HK", "exchange": "HKEX", "top_posts": [{"text": "</script><img src=x>"}]}
    report.build([a], feat, model.evaluate(wf), {"warnings": []})
    assert "</script><img" not in (tmp_path / "report.html").read_text(encoding="utf-8")


def test_apify_backend_round_trip(monkeypatch):
    """Same jobs in, same page shape out, and a failed run is an error rather than empty data."""
    from sentiment_agent import fetch
    sent = {}

    class Client:
        status = "SUCCEEDED"

        def actor(self, name):
            sent["actor"] = name
            return self

        def call(self, run_input, **_):
            sent["input"] = run_input
            return {"status": self.status, "id": "r", "defaultDatasetId": "d"}

        def dataset(self, _):
            return self

        def iterate_items(self):
            return iter({"url": u["url"], "meta": u["userData"]["meta"], "body": "x"} for u in sent["input"]["startUrls"])

    client = Client()
    monkeypatch.setattr(fetch, "_apify", lambda: client)
    jobs = [{"url": "https://e.com/1", "meta": {"ticker": "0700.HK"}, "pause": 1}]
    assert fetch.fetch_pages(jobs, "apify") == [{"url": "https://e.com/1", "meta": {"ticker": "0700.HK"}, "body": "x"}]
    assert sent["actor"] == "apify/cheerio-scraper"
    client.status = "FAILED"
    with pytest.raises(RuntimeError):
        fetch.fetch_pages(jobs, "apify")


def test_waits_for_a_free_apify_slot():
    from sentiment_agent import fetch

    class Busy(fetch.ApifyApiError):
        def __init__(self, text):
            Exception.__init__(self, text)

    replies = iter([Busy("exceed your limit of 5 concurrent Actor runs"), "done"])

    def call():
        r = next(replies)
        if isinstance(r, Exception):
            raise r
        return r

    assert fetch._start(call, wait=0) == "done"
    with pytest.raises(fetch.ApifyApiError):
        fetch._start(lambda: (_ for _ in ()).throw(Busy("other problem")), wait=0)
