"""Assets, sources and run settings. Everything you would want to change lives here."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUTPUT = ROOT / "output"

REPORT_DAYS = 10  # window the brief asks for: drives the report
TRAIN_DAYS = 60  # longer history, so the sentiment model has something to learn from

# Apify actors
ACTOR_CHEERIO = "apify/cheerio-scraper"  # Naver boards + Telegram previews
ACTOR_LIHKG = "claude_code_reviewer/lihkg-scraper-en"  # LIHKG keyword search


@dataclass(frozen=True)
class Exchange:
    code: str
    name: str
    tz: str
    close: str  # local closing time
    currency: str
    lang: str
    social: tuple[str, ...]
    telegram: tuple[str, ...]


@dataclass(frozen=True)
class Asset:
    ticker: str  # Yahoo symbol
    name: str
    exchange: str
    keywords: tuple[str, ...]  # a post must contain one of these (boards excepted)
    search: tuple[str, ...]  # queries sent to Telegram, and to LIHKG unless they are stock codes
    news_query: str

    @property
    def words(self) -> list[str]:
        """Search terms without the stock codes, which forum users rarely write."""
        return [q for q in self.search if not q.isdigit()]

    @property
    def code(self) -> str:
        return self.ticker.split(".")[0]


EXCHANGES = {
    "HKEX": Exchange("HKEX", "Hong Kong", "Asia/Hong_Kong", "16:00", "HKD", "zh", ("etnet", "lihkg", "telegram"),
                     ("gelonghuinews", "Financial_Express", "jin10data", "hkej_news", "zaihuapd", "FinanceNewsDaily")),
    "KRX": Exchange("KRX", "Korea", "Asia/Seoul", "15:30", "KRW", "ko", ("naver", "telegram"),
                    ("FastStockNews", "YeouidoStory2", "butler_works", "yuantaresearch")),
}

ASSETS = [
    Asset("0700.HK", "Tencent", "HKEX", ("騰訊", "腾讯", "tencent", "00700"), ("腾讯", "騰訊", "00700"), "騰訊 股價"),
    Asset("9988.HK", "Alibaba", "HKEX", ("阿里巴巴", "阿里", "alibaba", "09988"), ("阿里", "阿里巴巴", "09988"), "阿里巴巴 股價"),
    Asset("3690.HK", "Meituan", "HKEX", ("美團", "美团", "meituan", "03690"), ("美团", "美團", "03690"), "美團 股價"),
    Asset("1810.HK", "Xiaomi", "HKEX", ("小米", "xiaomi", "01810"), ("小米", "01810"), "小米集團 股價"),
    Asset("1211.HK", "BYD", "HKEX", ("比亞迪", "比亚迪", "byd", "01211"), ("比亚迪", "比亞迪", "01211"), "比亞迪 股價"),
    Asset("005930.KS", "Samsung Electronics", "KRX", ("삼성전자", "005930"), ("삼성전자",), "삼성전자 주가"),
    Asset("000660.KS", "SK Hynix", "KRX", ("하이닉스", "000660"), ("SK하이닉스",), "SK하이닉스 주가"),
    Asset("373220.KS", "LG Energy Solution", "KRX", ("에너지솔루션", "엔솔", "373220"), ("LG에너지솔루션",), "LG에너지솔루션 주가"),
    Asset("035420.KS", "NAVER", "KRX", ("네이버", "naver", "035420"), ("네이버",), "네이버 주가"),
    Asset("005380.KS", "Hyundai Motor", "KRX", ("현대차", "현대자동차", "005380"), ("현대차",), "현대차 주가"),
]
