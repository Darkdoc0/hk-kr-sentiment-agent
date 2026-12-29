"""python -m sentiment_agent run | check"""
from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from . import model, news, prices, report, sentiment, signals, social
from .config import ASSETS, DATA, EXCHANGES, OUTPUT, REPORT_DAYS, ROOT, TRAIN_DAYS

log = logging.getLogger("sentiment_agent")
LOG = OUTPUT / "predictions.csv"


def run(args) -> None:
    DATA.mkdir(exist_ok=True)
    OUTPUT.mkdir(exist_ok=True)
    now = pd.Timestamp.now("UTC")
    cache = DATA / f"raw_{args.backend}.pkl"
    if args.cached:
        if not cache.exists():
            raise SystemExit("No cached data yet. Run once without --cached.")
        raw = pd.read_pickle(cache)
    else:
        with ThreadPoolExecutor(3) as pool:
            s = pool.submit(social.collect, args.train_days, args.backend)
            n = pool.submit(news.collect, args.train_days, args.backend)
            raw = {"social": s.result(), "news": n.result(), "at": now, "days": args.train_days}
        pd.to_pickle(raw, cache)
    at, days = raw["at"], raw["days"]
    posts, articles = raw["social"], raw["news"]
    names = {a.ticker: a.keywords for a in ASSETS}
    # A Naver post is on its stock's own board, so all of it counts.
    posts["score"] = [sentiment.score(x) if src == "naver" else sentiment.score_about(x, names[t])
                      for x, src, t in zip(posts.text, posts.source, posts.ticker)]
    articles["score"] = [sentiment.score_about(x, names[t]) for x, t in zip(articles.text, articles.ticker)]

    # Bars stop at collection time, so cached posts are never paired with later prices.
    bars = prices.load(now=at)
    feat = model.sentiment_features(model.price_features(bars), posts, articles, at - pd.Timedelta(days=days))
    wf = model.walk_forward(feat)
    ev = model.evaluate(wf)
    fc = model.forecast(feat, wf)
    rows = signals.summarise(posts, articles, bars, fc, at - pd.Timedelta(days=REPORT_DAYS))

    warnings = []
    if args.backend == "direct":
        warnings.append("Test run: posts were fetched directly and news came from Google News, not Apify and Exa.")
    for ex in EXCHANGES.values():
        for source in ex.social:
            missing = [r["name"] for r in rows if r["exchange"] == ex.code and source not in r["by_source"]]
            if missing:
                warnings.append(f"No {report.SOURCE_NAMES[source]} posts in the last {REPORT_DAYS} days for {', '.join(missing)}.")
    ups = sum(r["pred_ret"] > 0 for r in rows)
    best = max(rows, key=lambda r: abs(r["pred_ret"]))
    text = (f"The model expects {ups} of {len(rows)} tickers to rise. Its largest call is {best['name']} at "
            f"{100 * (np.exp(best['pred_ret']) - 1):+.2f}%. The likely range is far wider than any predicted move.")
    report.build(rows, feat, ev, {
        "generated": f"{at:%d %b %Y %H:%M}", "prices_to": f"{bars.date.max():%d %b}", "report_days": REPORT_DAYS, "warnings": warnings, "forecast_text": text,
        "social_via": "Apify" if args.backend == "apify" else "direct requests",
        "news_via": {"exa": "Exa", "tavily": "Tavily", "google_news_rss": "Google News"}[articles.provider.iloc[0]]})
    wf[["date", "ticker", "close", "next_ret", "pred_price", "pred_full", "half_width", "covered"]].to_csv(
        OUTPUT / "walk_forward.csv", index=False)
    (OUTPUT / "metrics.json").write_text(json.dumps({**ev, "sentiment_coefficients": fc.attrs["coef"]}, indent=2), encoding="utf-8")
    new = fc[["ticker", "date", "close", "pred_price", "lo", "hi"]].assign(made_at=f"{at:%Y-%m-%dT%H:%MZ}", backend=args.backend)
    old = pd.read_csv(LOG, parse_dates=["date"]) if LOG.exists() else new.iloc[:0]
    pd.concat([old, new]).drop_duplicates(["ticker", "date", "backend"], keep="last").to_csv(LOG, index=False)

    print(pd.DataFrame(rows)[["exchange", "ticker", "name", "price", "mentions", "sentiment", "direction", "crowd_position",
                              "support", "resistance", "pred_price", "model_position"]]
          .sort_values(["exchange", "mentions"], ascending=[True, False]).round(2).to_string(index=False))
    print("\n" + report.verdict(ev))
    print(f"\nReport: {OUTPUT / 'report.html'}")


def settle(preds: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """Attach the first close after each prediction.

    Dropped: rows with no such close yet, and rows made after it, which are not forecasts.
    """
    done = []
    for p in preds.itertuples(index=False):
        d = bars[bars.ticker == p.ticker].sort_values("date")
        base, later = d[d.date == p.date], d[d.date > p.date]
        if len(later) and len(base) and pd.Timestamp(p.made_at) < later.close_utc.iloc[0]:
            # Compare returns: adjusted closes shift after a dividend, returns do not.
            real = p.close * later.close.iloc[0] / base.close.iloc[0]
            done.append({**p._asdict(), "actual_date": later.date.iloc[0].date(), "actual": real,
                         "error_pct": 100 * (p.pred_price / real - 1), "no_change_error_pct": 100 * (p.close / real - 1),
                         "direction_right": np.sign(p.pred_price - p.close) == np.sign(real - p.close),
                         "in_range": p.lo <= real <= p.hi})
    return pd.DataFrame(done)


def check(_args) -> None:
    if not LOG.exists():
        raise SystemExit("No predictions saved yet. Run the pipeline first.")
    out = settle(pd.read_csv(LOG, parse_dates=["date"]), prices.load())
    if out.empty:
        print("No predicted session has closed yet. Try again after the next market close.")
        return
    out.to_csv(OUTPUT / "checked.csv", index=False)
    print(out[["ticker", "date", "actual_date", "close", "pred_price", "actual", "error_pct", "direction_right", "in_range"]].round(2).to_string(index=False))
    print(f"\nMean absolute error {out.error_pct.abs().mean():.2f}% (no-change guess {out.no_change_error_pct.abs().mean():.2f}%), "
          f"direction right {out.direction_right.mean():.0%}, inside 80% range {out.in_range.mean():.0%}, n={len(out)}")


def main() -> None:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(prog="sentiment_agent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="collect, validate, predict and write the report")
    r.add_argument("--backend", choices=["apify", "direct"], default="apify")
    r.add_argument("--train-days", type=int, default=TRAIN_DAYS)
    r.add_argument("--cached", action="store_true", help="reuse the last collected posts and news")
    sub.add_parser("check", help="compare saved predictions with what happened")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    {"run": run, "check": check}[args.cmd](args)


if __name__ == "__main__":
    main()
