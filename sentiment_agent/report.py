"""Self-contained HTML report (no external scripts) plus a CSV of the same summary."""
from __future__ import annotations

import json

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup

from .config import EXCHANGES, OUTPUT, ROOT

SOURCE_NAMES = {"etnet": "ETNet commentary", "lihkg": "LIHKG", "naver": "Naver Finance boards", "telegram": "Telegram"}


def verdict(ev: dict) -> str:
    """Plain-language reading of the test, driven by the confidence intervals."""
    full = next(m for m in ev["models"] if m["model"] == "Price + sentiment")
    if full["gain_lo"] > 0:
        a = f"The model beat a plain \"no change\" guess, cutting error by {full['gain_pct']:.1f}%."
    elif full["gain_hi"] < 0:
        a = f"The model did worse than a plain \"no change\" guess, adding {-full['gain_pct']:.1f}% to the error."
    else:
        a = "The model did not reliably beat a plain \"no change\" guess: the difference is within noise."
    if ev["sentiment_lo"] > 0:
        b = f"Adding sentiment cut error by a further {ev['sentiment_gain']:.1f}% compared with prices alone."
    elif ev["sentiment_hi"] < 0:
        b = f"Adding sentiment made predictions worse than prices alone, by {-ev['sentiment_gain']:.1f}%."
    else:
        b = (f"Adding sentiment changed error by {-ev['sentiment_gain']:+.1f}% "
             f"(95% range {-ev['sentiment_hi']:+.1f}% to {-ev['sentiment_lo']:+.1f}%), so its value is unproven.")
    return f"{a} {b}"


def build(assets: list[dict], feat: pd.DataFrame, ev: dict, meta: dict) -> None:
    OUTPUT.mkdir(exist_ok=True)
    for a in assets:
        d = feat[feat.ticker == a["ticker"]].sort_values("date").tail(60)
        a["bars"] = [{"d": f"{r.date:%d %b}", "c": r.close,
                      "s": round((r.forum + r.telegram) / 2, 3) if r.has_sent else None} for r in d.itertuples()]
    exchanges = [{"code": e.code, "name": e.name,
                  "note": f"Social sources: {', '.join(SOURCE_NAMES[s] for s in e.social)}."} for e in EXCHANGES.values()]
    meta = {**meta, "verdict": verdict(ev)}
    env = Environment(loader=FileSystemLoader(ROOT / "sentiment_agent"), autoescape=select_autoescape(["j2", "html"]))
    # Scraped text is untrusted: "<" is escaped so it cannot close the script tag.
    blob = json.dumps({"assets": assets, "exchanges": exchanges}, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    html = env.get_template("report.html.j2").render(m=meta, ev=ev, data=Markup(blob))
    (OUTPUT / "report.html").write_text(html, encoding="utf-8")
    drop = {"bars", "top_posts", "top_news", "by_source"}
    pd.DataFrame([{k: v for k, v in a.items() if k not in drop} for a in assets]).to_csv(
        OUTPUT / "summary.csv", index=False, encoding="utf-8-sig")
