"""Per-ticker summary for the report window: mentions, sentiment, positions, levels."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import sentiment
from .config import ASSETS, EXCHANGES
from .prices import levels, quoted_prices

FLAT_SHARE = 0.25  # act only when the forecast exceeds this share of a normal day's move


def engagement(p: pd.DataFrame) -> pd.Series:
    """Log scale, so one viral post counts more but cannot drown out everyone else."""
    e = p[["likes", "dislikes", "replies", "reposts"]].astype(float).fillna(0).sum(axis=1)
    return 1 + np.log1p(e) + np.log1p(p.views.astype(float).fillna(0) / 100)


def weighted(score: pd.Series, w: pd.Series) -> float:
    return float((score * w).sum() / w.sum()) if len(score) else 0.0


def summarise(social: pd.DataFrame, news: pd.DataFrame, bars: pd.DataFrame, fc: pd.DataFrame, since: pd.Timestamp) -> list[dict]:
    social, news = social[social.ts_utc >= since], news[news.ts_utc >= since]
    out = []
    for a in ASSETS:
        ex = EXCHANGES[a.exchange]
        p, w, d = social[social.ticker == a.ticker], news[news.ticker == a.ticker], bars[bars.ticker == a.ticker]
        f = fc[fc.ticker == a.ticker].iloc[0]
        # Average each source first, so the busier one does not decide alone. As in the model,
        # n / (n + 5) pulls sources with few posts towards neutral.
        by_source = {s: weighted(g.score, engagement(g)) * len(g) / (len(g) + 5) for s, g in p.groupby("source")}
        parts = [*by_source.values()] + ([float(w.score.sum() / (len(w) + 5))] if len(w) else [])
        sent = float(np.mean(parts)) if parts else 0.0
        pos = p.text.map(lambda t: sentiment.position(t, ex.lang))
        longs, shorts = int((pos > 0).sum()), int((pos < 0).sum())
        price = float(d.close.iloc[-1])
        quoted = [q for t in p.text for q in quoted_prices(t, price, ex.currency)]
        holders = p[p.verified_holder]
        edge = f.pred_ret / f.vol
        top = p[p.score != 0].assign(e=lambda x: engagement(x) * x.score.abs()).nlargest(3, "e")
        out.append({
            "ticker": a.ticker, "name": a.name, "exchange": a.exchange, "currency": ex.currency,
            "price": price, "price_date": str(d.date.iloc[-1].date()), "day_change": float(d.close.iloc[-1] / d.close.iloc[-2] - 1),
            "mentions": int(round(p.weight.sum())), "posts": len(p), "news_count": len(w),
            "by_source": {s: {"posts": len(g), "mentions": int(round(g.weight.sum())), "sentiment": by_source[s]}
                          for s, g in p.groupby("source")},
            "authors": int(p.author.nunique()), "followers": float(p.followers.max()) if p.followers.notna().any() else None,
            "sentiment": sent, "news_sentiment": float(w.score.mean()) if len(w) else None,
            "direction": sentiment.label(sent),
            "signal_share": float((p.score != 0).mean()) if len(p) else 0.0,
            "longs": longs, "shorts": shorts,
            "crowd_position": "Long" if longs > 1.25 * shorts and longs >= 5 else "Short" if shorts > 1.25 * longs and shorts >= 5
            else "Mixed" if longs + shorts >= 5 else "Too few",
            "holder_posts": len(holders), "holder_sentiment": float(holders.score.mean()) if len(holders) >= 10 else None,
            **levels(d), "crowd_price": float(np.median(quoted)) if len(quoted) >= 5 else None, "crowd_price_n": len(quoted),
            "pred_price": float(f.pred_price), "pred_ret": float(f.pred_ret), "lo": float(f.lo), "hi": float(f.hi),
            "pred_price_only": float(f.pred_price_only),
            "model_position": "Long" if edge > FLAT_SHARE else "Short" if edge < -FLAT_SHARE else "Flat",
            "top_posts": [dict(source=r.source, when=f"{r.ts_utc:%d %b %H:%M} UTC", text=r.text[:140], score=r.score, url=r.url)
                          for r in top.itertuples()],
            "top_news": [dict(when=f"{r.ts_utc:%d %b}", text=r.title[:120], score=r.score, url=r.url)
                         for r in w.assign(scored=w.score != 0).sort_values(["scored", "ts_utc"], ascending=False).head(3).itertuples()],
        })
    return out
