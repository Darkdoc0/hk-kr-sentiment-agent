"""n+1 close prediction and its out-of-sample check.

Two stages, because the data are lopsided: about two years of prices, about two months of posts.
  1. Ridge on price features (all history) predicts the next return.
  2. Ridge on sentiment features predicts what stage 1 missed.
Penalties are fixed up front, not tuned on the test days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .prices import assign_bar

PRICE_X = ["r1", "r5", "r20", "ma_gap", "range_pos", "vol_ratio"]
SENT_X = ["forum_z", "telegram_z", "news_z", "buzz_z", "sent_change"]
MIN_SENT_DAYS = 15  # trading days of posts seen before the first test day
ALPHA_PRICE, ALPHA_SENT = 100.0, 50.0
INTERVAL = 0.80


def price_features(bars: pd.DataFrame) -> pd.DataFrame:
    out = []
    for _, d in bars.groupby("ticker", sort=False):
        d = d.sort_values("date").copy()
        logp = np.log(d.close)
        r = logp.diff()
        d["vol"] = r.rolling(20).std()
        d["r1"], d["r5"], d["r20"] = r / d.vol, logp.diff(5) / d.vol / 5**.5, logp.diff(20) / d.vol / 20**.5
        d["ma_gap"] = (logp - logp.rolling(20).mean()) / d.vol
        d["range_pos"] = ((d.close - d.low) / (d.high - d.low).replace(0, np.nan)).fillna(0.5)
        d["vol_ratio"] = np.log((d.volume + 1) / (d.volume.rolling(20).mean() + 1))
        d["next_ret"] = r.shift(-1)
        d["target"] = d.next_ret / d.vol
        d["target_utc"] = d.close_utc.shift(-1)
        out.append(d)
    return pd.concat(out, ignore_index=True).dropna(subset=["vol", *PRICE_X])


def sentiment_features(feat: pd.DataFrame, social: pd.DataFrame, news: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Daily sentiment per ticker, using only text published by that day's close.

    Likes and views are left out on purpose: we see their totals as of today, which on
    a past date would be information from the future.
    """
    out = []
    for ticker, d in feat.groupby("ticker", sort=False):
        d = d.sort_values("date").reset_index(drop=True)
        n = len(d)

        def daily(posts: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            bar = assign_bar(posts.ts_utc, d.close_utc)
            ok = bar < n
            total = np.bincount(bar[ok], posts.score[ok], minlength=n)
            count = np.bincount(bar[ok], minlength=n)
            volume = np.bincount(bar[ok], posts.weight[ok], minlength=n) if "weight" in posts else count
            return total / (count + 5), volume  # +5 pulls thin days towards neutral

        s, w = social[social.ticker == ticker], news[news.ticker == ticker]
        tg = s.source == "telegram"
        d["forum"], v1 = daily(s[~tg])
        d["telegram"], v2 = daily(s[tg])
        d["news"], _ = daily(w)
        d["buzz"] = np.log1p(v1 + v2)
        # First bar whose whole posting window falls inside the collected history.
        d["has_sent"] = d.close_utc.shift(1) >= start
        live = d[d.has_sent]
        for c in ("forum", "telegram", "news", "buzz"):
            past = live[c].shift(1).expanding(5)  # standardise against the ticker's own past only
            d[f"{c}_z"] = ((live[c] - past.mean()) / (past.std() + 1e-3)).clip(-3, 3)
        d["sent_change"] = (d.forum_z + d.telegram_z).diff()
        d[SENT_X] = d[SENT_X].fillna(0.0)
        out.append(d)
    return pd.concat(out, ignore_index=True)


def _ridge(alpha: float):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vol-scaled predictions: (price only, price + sentiment), and the sentiment coefficients."""
    base = _ridge(ALPHA_PRICE).fit(train[PRICE_X], train.target.clip(-4, 4))
    p0 = base.predict(test[PRICE_X])
    s = train[train.has_sent]
    if s.date.nunique() < MIN_SENT_DAYS:
        return p0, p0, np.zeros(len(SENT_X))
    second = _ridge(ALPHA_SENT).fit(s[SENT_X], s.target.clip(-4, 4) - base.predict(s[PRICE_X]))
    return p0, p0 + second.predict(test[SENT_X]), second[-1].coef_


def walk_forward(feat: pd.DataFrame) -> pd.DataFrame:
    """Predict each test day using only rows whose outcome was already known at that close."""
    known = feat.dropna(subset=["target"])
    days = np.sort(known[known.has_sent].date.unique())[MIN_SENT_DAYS:]
    parts = []
    for day in days:
        for _, test in known[known.date == day].groupby("exchange"):
            # Seoul closes before Hong Kong, so the cut-off is a time, not a date.
            train = known[known.target_utc <= test.close_utc.min()]
            p0, p1, _ = fit_predict(train, test)
            parts.append(test.assign(pred_price=p0 * test.vol, pred_full=p1 * test.vol))
    if not parts:
        raise RuntimeError(f"Need more than {MIN_SENT_DAYS} trading days of posts to validate; raise --train-days")
    wf = pd.concat(parts, ignore_index=True)
    wf["pred_naive"] = 0.0
    err = ((wf.next_ret - wf.pred_full) / wf.vol).abs()
    # Interval width for a day comes from earlier test days only.
    q = {d: err[wf.date < d].quantile(INTERVAL) if (wf.date < d).sum() >= 30 else np.nan for d in days}
    wf["half_width"] = wf.date.map(q) * wf.vol
    wf["covered"] = np.where(wf.half_width.notna(), (wf.next_ret - wf.pred_full).abs() <= wf.half_width, np.nan)
    return wf


def evaluate(wf: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Errors, hit rates and 95% intervals. Whole days are resampled: tickers move together."""
    names = {"naive": "No change", "price": "Price only", "full": "Price + sentiment"}
    day = pd.factorize(wf.date)[0]
    k = day.max() + 1
    picks = np.random.default_rng(seed).integers(0, k, (n_boot, k))
    per_day = lambda x: np.bincount(day, x, minlength=k)
    rows = []
    ae = {m: (wf.next_ret - wf[f"pred_{m}"]).abs().to_numpy() for m in names}
    moved = (wf.next_ret != 0).to_numpy()
    for m, name in names.items():
        # Paired: improvement in absolute error over "No change", in percent of its error.
        a, b = per_day(ae[m]), per_day(ae["naive"])
        gain = 100 * (1 - a[picks].sum(1) / b[picks].sum(1))
        row = dict(model=name, mae_pct=100 * ae[m].mean(), rmse_pct=100 * ((wf.next_ret - wf[f"pred_{m}"])**2).mean()**.5,
                   gain_pct=100 * (1 - ae[m].sum() / ae["naive"].sum()),
                   gain_lo=np.quantile(gain, .025), gain_hi=np.quantile(gain, .975))
        if m != "naive":
            hit = (np.sign(wf[f"pred_{m}"]) == np.sign(wf.next_ret)).to_numpy() & moved
            h, c = per_day(hit.astype(float)), per_day(moved.astype(float))
            boot = 100 * h[picks].sum(1) / c[picks].sum(1)
            row |= dict(hit_pct=100 * hit.sum() / moved.sum(), hit_lo=np.quantile(boot, .025), hit_hi=np.quantile(boot, .975))
        rows.append(row)
    a, b = per_day(ae["full"]), per_day(ae["price"])
    add = 100 * (1 - a[picks].sum(1) / b[picks].sum(1))
    return {"models": rows, "n": len(wf), "days": int(k), "up_share": 100 * float((wf.next_ret > 0).sum() / moved.sum()),
            "coverage": 100 * float(np.nanmean(wf.covered)) if wf.covered.notna().any() else None,
            "sentiment_gain": 100 * (1 - ae["full"].sum() / ae["price"].sum()),
            "sentiment_lo": float(np.quantile(add, .025)), "sentiment_hi": float(np.quantile(add, .975)),
            "first": str(wf.date.min().date()), "last": str(wf.date.max().date())}


def forecast(feat: pd.DataFrame, wf: pd.DataFrame) -> pd.DataFrame:
    """n+1 forecast from each ticker's latest completed bar."""
    last = feat.sort_values("date").groupby("ticker").tail(1)
    known = feat.dropna(subset=["target"])
    p0, p1, coef = fit_predict(known, last)
    q = ((wf.next_ret - wf.pred_full) / wf.vol).abs().quantile(INTERVAL)
    f = last[["ticker", "exchange", "date", "close", "vol"]].copy()
    f["pred_ret"] = p1 * last.vol
    f["pred_price"] = f.close * np.exp(f.pred_ret)
    f["pred_price_only"] = f.close * np.exp(p0 * last.vol)
    f["lo"], f["hi"] = f.close * np.exp(f.pred_ret - q * f.vol), f.close * np.exp(f.pred_ret + q * f.vol)
    f.attrs["coef"] = dict(zip(SENT_X, coef))
    return f.reset_index(drop=True)
