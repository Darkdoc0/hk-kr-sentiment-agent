# Sentiment price prediction agent: Hong Kong and Korea

Reads social posts and news about 10 stocks, scores their sentiment, predicts the next daily close, and tests those predictions on days the model had not seen.

## Run it

Python 3.10 or newer.

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp; then add your tokens
python -m sentiment_agent run
```

Open `output/report.html`. After the next market close, compare the predictions with what happened:

```
python -m sentiment_agent check
```

| Option | Effect |
|---|---|
| `--backend direct` | Fetch the same pages without Apify, and news from Google News. Needs no tokens; for testing only. |
| `--cached` | Reuse the last collected posts and news. |
| `--train-days 60` | How much history the model learns from. The report always covers the last 10 days. |

Tests: `python -m pytest`

## Sources

| Exchange | Assets | Social sources | News |
|---|---|---|---|
| HKEX | Tencent, Alibaba, Meituan, Xiaomi, BYD | ETNet stock commentary, Telegram (6 channels), LIHKG | Exa, or Tavily |
| KRX | Samsung Electronics, SK Hynix, LG Energy Solution, NAVER, Hyundai Motor | Naver Finance boards, Telegram (4 channels) | Exa, or Tavily |

| Apify actor | Used for |
|---|---|
| `apify/cheerio-scraper` | Naver boards, Telegram public previews, ETNet commentary |
| `claude_code_reviewer/lihkg-scraper-en` | LIHKG keyword search (paid per thread; capped at $2 a run in code) |

Both actors run with Apify's *limited* permissions, so they cannot touch the rest of the account and need no approval click. A full run takes roughly 10 minutes, mostly because the collectors go easy on the sites.

Prices come from Yahoo Finance. Assets, keywords and channels are set in `sentiment_agent/config.py`.

## How it works

1. **Collect** (`social.py`, `news.py`). Every post gets a UTC time, text, engagement and, where the source shows it, a follower count. Author names are stored only as hashes.
2. **Align** (`prices.py`). A post belongs to the first price bar that closes after it. A post from Friday evening counts towards Monday's bar.
3. **Score** (`sentiment.py`). A Korean, Chinese and English finance word list gives each text a score from -1 to +1. In a market round-up, only the sentences that name the stock count.
4. **Extract** (`signals.py`). Per ticker: price, sentiment, direction, support and resistance, the positions posters describe, and the price levels they mention.
5. **Predict** (`model.py`). One ridge regression predicts the next return from prices. A second one uses sentiment to predict what the first one missed.
6. **Report** (`report.py`). One HTML file, sortable by mentions, sentiment or forecast.

### Sampling Naver's busy boards

Samsung's board gets thousands of posts a day, so reading newest-first never gets past today. Naver post ids increase over time and its list can start from any id, so the collector reads pages at evenly spaced ids across the whole period. How densely each page is packed gives the estimate of total mentions.

## Checking the predictions

- **Walk-forward test.** Each day is predicted by a model trained only on outcomes already known at that moment. Seoul closes before Hong Kong, so the cut-off is a time, not a date.
- **Date-only news counts as end of day.** Otherwise a story written after the close would look as if it was known before it.
- **Late forecasts do not count.** `check` ignores any forecast made after the close it was meant to predict.
- **No engagement in the model.** Likes and views are totals as of today. On a past date they would be information from the future, so they appear in the report but not in the model.
- **Fixed settings.** Model penalties were set in advance, not tuned on the test days.
- **Baseline.** Results are compared with guessing "no change". The 95% ranges resample whole days, because stocks move together.
- **Tests** confirm that changing future data does not change past predictions, and that the model finds a planted signal but not one in noise.

### Results (29 December 2026, Apify and Exa)

| Model | Mean abs. error | Direction right |
|---|---|---|
| No change | 2.30% | |
| Price only | 2.32% | 51.5% |
| Price + sentiment | 2.39% | 47.7% |

240 predictions over 24 trading days, 24 November to 28 December. **Neither model beat the "no change" guess, and sentiment did not improve on prices alone** (error +3.2%, 95% range -3.2% to +9.5%). The 80% ranges contained the actual close 86% of the time.

LIHKG returned no results during this run, through Apify or directly, so Hong Kong posts come from ETNet and Telegram. Every other page requested came back.

**First live check.** Forecasts saved on 28 December (a test run without Apify, Exa, ETNet or LIHKG) were compared with the 29 December closes: average error 1.31% against 1.53% for "no change", 5 of 10 directions right, 9 of 10 inside the 80% range. One day is far too little to draw a conclusion from. Run `check` again after each close to extend it.

## Limits

- 24 test days is a short sample. It can rule out a large effect, not a small one.
- The word list misses sarcasm and slang. It found a signal in about a third of Naver posts.
- LIHKG gives thread titles and reactions only: its replies endpoint was returning errors when this was built.
- ETNet's pieces are written by columnists, not retail investors, and carry no likes or views.
- Futu's community needs a login, so it was not used.
- Naver, LIHKG and ETNet do not show follower counts. Telegram's figure is channel subscribers.
- Hong Kong Telegram channels are mostly news feeds, so "crowd position" there often reflects reported trades.

Research project, not investment advice.
